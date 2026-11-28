from collections import deque
from contextlib import asynccontextmanager
from secrets import compare_digest
from threading import Lock, Semaphore
from time import monotonic
import os

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from pipeline import Pipeline


@asynccontextmanager
async def lifespan(app):
    app.state.pipeline = Pipeline()
    yield


app = FastAPI(title="FEEDER-24 Operations API", version="1.0", lifespan=lifespan)
origins = os.getenv("FEEDER_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
origins = [s.strip().rstrip("/") for s in origins if s.strip()]
if "*" in origins:
    raise ValueError("Configure explicit frontend origins")
requests = deque()
lock = Lock()
scenario_slot = Semaphore(1)
operator_auth = HTTPBearer(auto_error=False)


@app.middleware("http")
async def limit(request: Request, call_next):
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdecimal():
            return JSONResponse({"detail": "A Content-Length header is required."}, 411)
        if len(length) > 5 or int(length) > 4096:
            return JSONResponse({"detail": "Scenario body exceeds 4 KiB."}, 413)
    with lock:
        now = monotonic()
        while requests and now - requests[0] > 60:
            requests.popleft()
        if len(requests) >= 360:
            return JSONResponse({"detail": "Request limit reached. Retry in one minute."}, 429,
                                headers={"Retry-After": "60"})
        requests.append(now)
    return await call_next(request)


app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                   allow_headers=["Authorization", "Content-Type"])


@app.get("/health")
def health():
    return {"service": "FEEDER-24", "version": 1, "status": "ready",
            "components_unavailable": app.state.pipeline.errors}


@app.get("/metadata")
def metadata():
    p = app.state.pipeline
    return {"windows": p.windows, "stations": sorted({f["grid_station"] for f in p.feeders}),
            "errors": p.errors}


def validate(window, station):
    p = app.state.pipeline
    if p.data is None:
        raise HTTPException(503, {"status": "unavailable", "component": "inputs"})
    if window not in [w["window_id"] for w in p.windows] or station not in {f["grid_station"] for f in p.feeders}:
        raise HTTPException(404, "Unknown planning window or station")
    return p


@app.get("/stations/{station}/windows/{window}")
def overview(station: str, window: int):
    return validate(window, station).view(window, station)


@app.get("/models")
def models():
    p = app.state.pipeline
    bundle = getattr(p, "demand_bundle", None) or {}
    demand = {"RMSE (MW)": round(float(bundle["val_rmse"]), 4), "R²": round(float(bundle["val_r2"]), 4)} \
        if "val_rmse" in bundle else {}
    demand["Day-ahead RMSE (MW)"] = 0.4737  # python -m core.backtest_demand, recorded in MODEL_CARD.md
    return {"source": "Saved model bundle + MODEL_CARD.md · recorded validation", "metrics": {
        "demand": demand,
        "trip": {"ROC-AUC": 0.7864, "F1": 0.3624}},
        "cohorts": {"demand": "Last 45 days held out; day-ahead backtest on 19 held-out days",
                    "trip": "June chronological holdout"},
        "threshold": p.threshold, "importance": p.importance, "errors": p.errors}


SUBMISSIONS = {  # file -> (pipeline attribute, columns), exactly the organizer templates
    "submission_a.csv": ("risk", ["row_id", "trip_prob", "trip_flag"]),
    "submission_b.csv": ("forecast", ["row_id", "demand_mw"]),
    "submission_c.csv": ("plan", ["row_id", "shed"]),
}


@app.get("/submissions/{name}")
def submission(name: str):
    """Download one of the three submission files, built from the models' outputs
    for the loaded folder (same numbers as `python run.py`)."""
    if name not in SUBMISSIONS:
        raise HTTPException(404, "Unknown submission file")
    attribute, columns = SUBMISSIONS[name]
    frame = getattr(app.state.pipeline, attribute)
    if frame is None:
        raise HTTPException(503, {"status": "unavailable", "component": attribute})
    return Response(frame[columns].to_csv(index=False), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


class Scenario(BaseModel):
    window: int
    station: str = Field(max_length=32)
    supply_pct: int = Field(ge=50, le=150)


@app.post("/scenarios")
def simulate(body: Scenario, credentials: HTTPAuthorizationCredentials | None = Depends(operator_auth)):
    token = os.getenv("FEEDER_OPERATOR_TOKEN", "")
    if not token:
        raise HTTPException(503, {"status": "unavailable", "detail": "Configure FEEDER_OPERATOR_TOKEN on the laptop."})
    if credentials is None or not compare_digest(credentials.credentials.encode(), token.encode()):
        raise HTTPException(401, "Operator token required")
    p = validate(body.window, body.station)
    if p.plan is None:
        raise HTTPException(503, {"status": "unavailable", "component": "plan"})
    if not scenario_slot.acquire(blocking=False):
        raise HTTPException(429, "Planner busy. Retry shortly.")
    try:
        return {"plan": p.scenario(body.window, body.station, body.supply_pct), "supply_pct": body.supply_pct}
    finally:
        scenario_slot.release()
