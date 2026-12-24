"""Point-in-time features for scheduled data exports."""

from bisect import bisect_right
from collections import defaultdict
from datetime import datetime
from math import cos, pi, sin


def moment(value):
    return datetime.fromisoformat(value).timestamp()


class History:
    def __init__(self, runs, events):
        self.runs = {run["run_id"]: run for run in runs}
        self.events = defaultdict(list)
        self.sources = defaultdict(list)
        self.finished = defaultdict(list)
        self.last_event = None
        self.append_events(events)

    def append_events(self, events):
        ordered = sorted(events, key=lambda row: (row["observed_at"], row["event_id"]))
        if not ordered:
            return True
        first_event = (ordered[0]["observed_at"], ordered[0]["event_id"])
        if self.last_event is not None and first_event < self.last_event:
            return False
        for event in ordered:
            flow = event["flow_id"]
            observed = moment(event["observed_at"])
            kind = event["event_type"]
            payload = event["payload"]
            run = self.runs.get(event["run_id"])
            if kind == "run_started" and isinstance(payload.get("source"), str):
                self.sources[flow].append((observed, payload["source"]))
            flow_sources = self.sources.get(flow)
            signals = [kind]
            if kind == "warning" and payload.get("code") in {
                "source_lag",
                "source_unstable",
            }:
                signals.append(payload["code"])
            if kind == "error" and payload.get("code") in {
                "SOURCE_TIMEOUT",
                "SCHEMA_MISMATCH",
                "OUT_OF_MEMORY",
                "TARGET_UNAVAILABLE",
                "TRANSIENT_ERROR",
            }:
                signals.append(payload["code"])
            if kind == "run_finished" and run:
                finished = moment(event["event_ts"])
                start = moment(run["scheduled_start_at"])
                deadline = moment(run["sla_deadline_at"])
                failed = payload.get("status") == "failed"
                if failed:
                    signals.append("failed")
                if failed or finished > deadline:
                    signals.append("late")
                self.finished[flow].append(
                    (
                        observed,
                        max(0, finished - start) / max(1, deadline - start),
                        int(failed),
                    )
                )
            for signal in signals:
                self.events["flow", flow, signal].append(observed)
                self.events["all", "", signal].append(observed)
                if flow_sources:
                    self.events["source", flow_sources[-1][1], signal].append(observed)
        self.last_event = (ordered[-1]["observed_at"], ordered[-1]["event_id"])
        return True

    def window(self, scope, group, signal, cutoff, hours):
        times = self.events.get((scope, group, signal), ())
        return bisect_right(times, cutoff) - bisect_right(times, cutoff - hours * 3600)

    def minutes_since(self, scope, group, signal, cutoff):
        times = self.events.get((scope, group, signal), ())
        count = bisect_right(times, cutoff)
        return min((cutoff - times[count - 1]) / 60, 1440) if count else 1440

    def one(self, run):
        cutoff = moment(run["prediction_at"])
        planned = datetime.fromisoformat(run["scheduled_start_at"])
        flow = run["flow_id"]
        visited = self.sources.get(flow, ())
        index = bisect_right(visited, (cutoff, "\U0010ffff"))
        source = visited[index - 1][1] if index else ""
        minutes = (planned.hour * 60 + planned.minute) / (24 * 60)
        result = {
            "hour_sin": sin(2 * pi * minutes),
            "hour_cos": cos(2 * pi * minutes),
            "hour": planned.hour,
            "weekday": planned.weekday(),
            "weekend": int(planned.weekday() >= 5),
            "day_of_month": planned.day,
            "month_start": int(planned.day <= 3),
            "month_end": int(planned.day >= 27),
            "sla_minutes": (moment(run["sla_deadline_at"]) - planned.timestamp()) / 60,
        }
        for scope, group, windows in (
            ("flow", flow, (3, 24, 72, 168)),
            ("source", source, (1, 3, 12, 24)),
            ("all", "", (1, 3, 24)),
        ):
            signals = (
                "source_lag",
                "source_unstable",
                "error",
                "retry_started",
                "failed",
                "late",
                "run_started",
            )
            for signal in signals:
                for hours in windows:
                    result[f"{scope}_{signal}_{hours}h"] = self.window(
                        scope, group, signal, cutoff, hours
                    )
                result[f"{scope}_{signal}_last_minutes"] = self.minutes_since(
                    scope, group, signal, cutoff
                )
                for minutes in (10, 30, 60):
                    result[f"{scope}_{signal}_{minutes}m"] = self.window(
                        scope, group, signal, cutoff, minutes / 60
                    )
        for code in (
            "SOURCE_TIMEOUT",
            "SCHEMA_MISMATCH",
            "OUT_OF_MEMORY",
            "TARGET_UNAVAILABLE",
            "TRANSIENT_ERROR",
        ):
            result[f"flow_{code}_24h"] = self.window("flow", flow, code, cutoff, 24)
        for signal in ("error", "failed", "late", "retry_started"):
            result[f"flow_rate_{signal}"] = (result[f"flow_{signal}_168h"] + 0.25) / (
                result["flow_run_started_168h"] + 4
            )
        previous = self.finished.get(flow, ())
        index = bisect_right(previous, (cutoff, float("inf"), 1))
        trailing = previous[max(0, index - 7) : index]
        result["last_runtime_ratio"] = trailing[-1][1] if trailing else -1.0
        result["last_failed"] = trailing[-1][2] if trailing else 0
        result["mean_recent_runtime_ratio"] = (
            sum(v[1] for v in trailing) / len(trailing) if trailing else -1.0
        )
        result["max_recent_runtime_ratio"] = max((v[1] for v in trailing), default=-1.0)
        result["flow_key"] = (
            int(flow.rsplit("_", 1)[-1]) if flow.rsplit("_", 1)[-1].isdigit() else -1
        )
        for key in (
            "src_crm",
            "src_erp",
            "src_tms",
            "src_wms",
            "src_pos",
            "src_dwh",
            "src_mobile",
        ):
            result[key] = int(source == key)
        return result


def baseline_flags(features):
    error = features["flow_error_3h"] > 0
    sla = features["source_source_lag_1h"] >= 2
    return int(error), int(sla)


def risk_probabilities(artifact, matrix):
    critical = artifact["critical"].predict_proba(matrix)[:, 1]
    weight = artifact["critical_weight"]
    return tuple(
        (1 - weight) * artifact[name].predict_proba(matrix)[:, 1] + weight * critical
        for name in ("error", "sla")
    )
