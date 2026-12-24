"""Train export risk models on the open chronological split."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve

from app.features import History, risk_probabilities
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
    valid = [i for i in range(len(thresholds)) if recall[i] >= 0.82]
    i = max(valid, key=lambda index: (precision[index], thresholds[index]))
    return float(thresholds[i]), float(precision[i]), float(recall[i])


def train(directory, destination):
    runs, events, outcomes = load_open(directory)
    labeled = sorted(
        (run for run in runs if run["run_id"] in outcomes),
        key=lambda run: run["prediction_at"],
    )
    history = History(runs, events)
    features = pd.DataFrame([history.one(run) for run in labeled]).drop(
        columns=["day_of_month", "flow_key", "month_start", "month_end"]
    )
    dates = pd.Series([run["prediction_at"][:10] for run in labeled])
    before = dates.lt("2025-10-23")
    validate = ~before
    labels = pd.DataFrame(
        {
            name: [outcomes[run["run_id"]][key] for run in labeled]
            for name, key in (("error", "y_error"), ("sla", "y_sla_breach"))
        }
    )
    labels["critical"] = labels["error"] | labels["sla"]
    result = {
        "thresholds": {},
        "columns": list(features.columns),
        "version": "open-2025-11-11-joint",
        "critical_weight": 0.65,
    }
    for name in labels:
        result[name] = HistGradientBoostingClassifier(
            max_iter=225,
            max_leaf_nodes=9,
            min_samples_leaf=55,
            learning_rate=0.055,
            l2_regularization=20,
            random_state=23,
        ).fit(features.loc[before], labels.loc[before, name])
    probabilities = risk_probabilities(result, features.loc[validate])
    for name, probability in zip(("error", "sla"), probabilities, strict=True):
        threshold, precision, recall = threshold_for(labels.loc[validate, name], probability)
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
