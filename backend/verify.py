"""Local integration regression against the original three-lane pipeline."""
import os
import secrets
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from app import app
from run import generate_submissions

token = secrets.token_urlsafe(24)
with patch.dict(os.environ, FEEDER_OPERATOR_TOKEN=token), TestClient(app) as client:
    assert client.get("/health").json()["components_unavailable"] == {}
    meta = client.get("/metadata").json()
    p = app.state.pipeline
    folder = os.getenv("FEEDER_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data/test"))
    risk, demand, plan = generate_submissions(folder)
    for got, reference, cols in [(p.risk, risk, ["trip_prob","trip_flag"]),
                                  (p.forecast, demand, ["demand_mw"]), (p.plan, plan, ["shed"])]:
        aligned = got.set_index("row_id").loc[reference.row_id, cols]
        np.testing.assert_allclose(aligned, reference[cols], rtol=1e-10, atol=1e-10)
    s, w = meta["stations"][0], meta["windows"][0]["window_id"]
    args = {"station": s, "window": w, "supply_pct": 100}
    view = client.get(f"/stations/{s}/windows/{w}").json()
    assert client.post("/scenarios", json=args).status_code == 401
    headers = {"Authorization": "Bearer " + token}
    baseline = client.post("/scenarios", json=args, headers=headers).json()["plan"]
    assert baseline == view["plan"]
    scenario = client.post("/scenarios", json={**args, "supply_pct": 70}, headers=headers).json()["plan"]
    critical = {f["feeder_id"] for f in view["feeders"] if f["critical"]}
    assert all(not r["shed"] for r in scenario if r["feeder_id"] in critical)
    assert client.post("/scenarios", json={**args, "supply_pct": 200}, headers=headers).status_code == 422
    assert client.get("/stations/unknown/windows/0").status_code == 404
    assert client.get("/health", headers={"Origin": "https://unrelated.invalid"}).headers.get("access-control-allow-origin") is None
    assert client.get("/health", headers={"Origin": "http://127.0.0.1:5173"}).headers["access-control-allow-origin"] == "http://127.0.0.1:5173"
    import io
    import pandas as pd
    for name, reference in [("submission_a.csv", risk), ("submission_b.csv", demand), ("submission_c.csv", plan)]:
        res = client.get("/submissions/" + name)
        assert res.status_code == 200 and res.headers["content-type"].startswith("text/csv")
        pd.testing.assert_frame_equal(pd.read_csv(io.StringIO(res.text)),
                                      pd.read_csv(io.StringIO(reference.to_csv(index=False))))
    assert client.get("/submissions/../app.py").status_code == 404
    assert client.get("/submissions/secret.csv").status_code == 404
    print(f"Matched {len(risk)} trip, {len(demand)} demand and {len(plan)} plan rows. "
          f"Scenario changed {sum(r['shed'] for r in baseline)} to {sum(r['shed'] for r in scenario)} feeder-hours.")
