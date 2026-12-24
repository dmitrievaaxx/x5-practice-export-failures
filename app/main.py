"""HTTP API for importing history and estimating export risk."""

from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import RLock

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.datastructures import UploadFile

from app import store
from app.features import History, baseline_flags


lock = RLock()
_history = None


@asynccontextmanager
async def lifespan(_app):
    store.initialize()
    yield


app = FastAPI(lifespan=lifespan)


def failure(code, message=None):
    return JSONResponse(
        {"error": {"code": code, "message": message or code}}, status_code=400
    )


@app.exception_handler(RequestValidationError)
async def invalid_request(_request, _error):
    return failure("INVALID_REQUEST", "Передайте массив строк run_ids")


def history():
    global _history
    if _history is None:
        _history = History(*store.observations())
    return _history


@lru_cache(maxsize=1)
def artifact():
    return joblib.load(Path(__file__).resolve().parents[1] / "model" / "risk.joblib")


def ingest(dataset, contents):
    global _history
    with lock:
        result, accepted = store.import_file(dataset, contents)
        if _history is not None:
            if dataset == "runs":
                _history.runs.update((row["run_id"], row) for row in accepted)
            elif dataset == "events" and not _history.append_events(accepted):
                _history = None
        return result


@app.get("/health")
def health():
    return {"status": "ok", "records": store.counts()}


@app.post("/import/{dataset}")
async def upload(dataset: str, request: Request):
    if dataset not in store.FIELDS:
        return failure("UNKNOWN_DATASET")
    try:
        async with request.form() as form:
            file = form.get("file")
            if not isinstance(file, UploadFile):
                return failure("FILE_REQUIRED")
            contents = await file.read()
    except Exception:
        return failure("FILE_REQUIRED")
    try:
        return await run_in_threadpool(ingest, dataset, contents)
    except store.FileError as error:
        return failure(error.code)


class Batch(BaseModel):
    run_ids: list[str]


def rows(payload):
    with lock:
        data = history()
        return [
            (key, data.one(data.runs[key]))
            for key in dict.fromkeys(payload.run_ids)
            if key in data.runs
        ]


@app.post("/features")
def features(payload: Batch):
    return {
        "features": [{"run_id": key, "values": values} for key, values in rows(payload)]
    }


@app.post("/baseline")
def baseline(payload: Batch):
    return {
        "predictions": [
            {"run_id": key, "error": e, "sla": s}
            for key, values in rows(payload)
            for e, s in [baseline_flags(values)]
        ]
    }


def scores(feature_rows):
    if not feature_rows:
        return []
    saved = artifact()
    matrix = pd.DataFrame(
        [values for _, values in feature_rows], columns=saved["columns"]
    )
    error = saved["error"].predict_proba(matrix)[:, 1]
    sla = saved["sla"].predict_proba(matrix)[:, 1]
    return [
        {"run_id": key, "p_error": float(pe), "p_sla": float(ps)}
        for (key, _), pe, ps in zip(feature_rows, error, sla, strict=True)
    ]


@app.post("/predict")
def predict(payload: Batch):
    return {"predictions": scores(rows(payload))}


def explain(values, error, sla):
    findings = []
    if values["source_source_unstable_3h"]:
        findings.append(
            f"За 3 часа у источника было предупреждений о нестабильности: {values['source_source_unstable_3h']}"
        )
    if values["source_source_lag_3h"]:
        findings.append(
            f"За 3 часа у источника было предупреждений о задержке: {values['source_source_lag_3h']}"
        )
    if values["flow_error_24h"]:
        findings.append(f"Ошибок этой выгрузки за 24 часа: {values['flow_error_24h']}")
    if values["last_runtime_ratio"] >= 0.75:
        findings.append(
            f"Последний запуск занял {values['last_runtime_ratio']:.0%} окна SLA"
        )
    if not findings:
        findings.append(
            "Модель оценивает риск как повышенный по расписанию и истории выгрузки"
        )
    if error and sla:
        recommendation = "Проверьте доступность источника, ошибки последнего запуска и очередь загрузки"
    elif error:
        recommendation = (
            "Проверьте доступность источника и коды ошибок предыдущих запусков"
        )
    else:
        recommendation = (
            "Проверьте задержки источника, очередь загрузки и запас до срока SLA"
        )
    return findings, recommendation


@app.post("/alerts")
def alerts(payload: Batch):
    features_by_run = rows(payload)
    thresholds = artifact()["thresholds"]
    result = []
    for (_, values), score in zip(
        features_by_run, scores(features_by_run), strict=True
    ):
        error = score["p_error"] >= thresholds["error"]
        sla = score["p_sla"] >= thresholds["sla"]
        reasons, recommendation = (
            explain(values, error, sla) if error or sla else ([], "")
        )
        result.append(
            dict(
                score,
                error=error,
                sla=sla,
                alert=error or sla,
                reasons=reasons,
                recommendation=recommendation,
            )
        )
    return {"alerts": result}


@app.get("/model")
def model():
    saved = artifact()
    return {"thresholds": saved["thresholds"], "version": saved["version"]}
