"""Train export risk models on the open chronological split."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.features import History
from app.store import checked_rows


def load_open(directory):
    runs, run_results = checked_rows(
        "runs", (directory / "runs.csv").read_bytes(), set()
    )
    known = {row["run_id"] for row in runs}
    events, event_results = checked_rows(
        "events", (directory / "events.csv").read_bytes(), known
    )
    outcomes, outcome_results = checked_rows(
        "outcomes", (directory / "outcomes.csv").read_bytes(), known
    )
    for result in (run_results, event_results, outcome_results):
        print(
            result["dataset"],
            {k: result[k] for k in ("accepted", "rejected", "skipped")},
            flush=True,
        )
    return runs, events, {row["run_id"]: row for row in outcomes}


def threshold_for(y, probability):
    precision, recall, thresholds = precision_recall_curve(y, probability)
    valid = [i for i in range(len(thresholds)) if recall[i] >= 0.75]
    i = max(valid, key=lambda index: (precision[index], thresholds[index]))
    return float(thresholds[i]), float(precision[i]), float(recall[i])


def train(directory, destination):
    runs, events, outcomes = load_open(directory)
    for row in runs:
        row["day"] = row["scheduled_start_at"][:10]
    labeled = [run for run in runs if run["run_id"] in outcomes]
    history = History(runs, events)
    features = pd.DataFrame([history.one(run) for run in labeled])
    dates = pd.Series([run["day"] for run in labeled])
    before = dates.lt("2025-10-23")
    validate = ~before
    result = {
        "thresholds": {},
        "columns": list(features.columns),
        "version": "open-2025-11-11",
    }
    for name, label in (("error", "y_error"), ("sla", "y_sla_breach")):
        y = pd.Series([outcomes[run["run_id"]][label] for run in labeled])
        candidates = [
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=600, C=0.15)),
            HistGradientBoostingClassifier(
                max_iter=250,
                max_leaf_nodes=15,
                min_samples_leaf=55,
                learning_rate=0.055,
                l2_regularization=7,
                random_state=23,
            ),
        ]
        evaluated = []
        for estimator in candidates:
            estimator.fit(features.loc[before], y.loc[before])
            values = threshold_for(
                y.loc[validate], estimator.predict_proba(features.loc[validate])[:, 1]
            )
            evaluated.append((*values, estimator))
        threshold, precision, recall, model = max(evaluated, key=lambda row: row[1])
        result[name] = model
        result["thresholds"][name] = threshold
        print(
            f"{name}: precision={precision:.4f}, recall={recall:.4f}, threshold={threshold:.6f}",
            flush=True,
        )
    destination.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump(result, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("model") / "risk.joblib"
    )
    options = parser.parse_args()
    train(options.data, options.output)
