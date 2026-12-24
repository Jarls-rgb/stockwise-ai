from __future__ import annotations

import json
from fastapi import FastAPI

from stockwise.config import ARTIFACTS_DIR
from stockwise.train import train_and_evaluate

app = FastAPI(title="StockWise AI", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> dict:
    path = ARTIFACTS_DIR / "metrics.json"
    if not path.exists():
        return train_and_evaluate()
    return json.loads(path.read_text(encoding="utf-8"))
