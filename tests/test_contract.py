from app.features import History
from app.store import checked_rows


def test_bad_event_does_not_reserve_its_key():
    raw = (
        "event_id,run_id,flow_id,event_ts,observed_at,event_type,payload\n"
        "e1,r1,flow_001,2025-11-01T10:00:00Z,2025-11-01T09:00:00Z,warning,{}\n"
        "e1,r1,flow_001,2025-11-01T10:00:00Z,2025-11-01T11:00:00Z,warning,{}\n"
    ).encode()
    rows, counts = checked_rows("events", raw, {"r1"})
    assert len(rows) == 1
    assert counts["skipped"] == 0
    assert counts["errors"] == [{"row": 1, "code": "OBSERVED_BEFORE_EVENT"}]


def test_late_event_cannot_change_an_earlier_prediction():
    run = dict(
        run_id="r1",
        flow_id="flow_001",
        prediction_at="2025-11-01T09:30:00Z",
        scheduled_start_at="2025-11-01T10:00:00Z",
        sla_deadline_at="2025-11-01T11:00:00Z",
    )
    event = dict(
        event_id="e1",
        run_id="r1",
        flow_id="flow_001",
        event_ts="2025-11-01T09:15:00Z",
        observed_at="2025-11-01T09:40:00Z",
        event_type="error",
        payload={"code": "SOURCE_TIMEOUT"},
    )
    assert History([run], []).one(run) == History([run], [event]).one(run)
    incremental = History([run], [])
    before = incremental.one(run)
    assert incremental.append_events([event])
    assert incremental.one(run) == before
    out_of_order = dict(event, event_id="e0", observed_at="2025-11-01T09:20:00Z")
    assert not incremental.append_events([out_of_order])
    assert incremental.one(run) == before
