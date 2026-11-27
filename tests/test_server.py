import shutil
import time
from pathlib import Path

from fastapi.testclient import TestClient

from vidagent.server import create_app

ROOT = Path(__file__).resolve().parents[1]


def wait_done(c: TestClient, pid: str, timeout: float = 60) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        d = c.get(f"/api/projects/{pid}").json()
        if d["job"]["state"] not in ("queued", "running"):
            return d
        time.sleep(0.2)
    raise TimeoutError


def test_api_flow(tmp_path):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    c = TestClient(create_app(tmp_path))

    assert c.get("/").status_code == 200
    assert {x["name"] for x in c.get("/api/configs").json()} >= {"mock", "demo", "local"}

    pid = c.post("/api/projects", json={"idea": "测试短片", "config": "mock"}).json()["id"]
    d = wait_done(c, pid)
    assert d["job"]["state"] == "done", d["job"]
    pr = d["project"]
    assert pr["final_video"] and len(pr["shots"]) == 3
    assert c.get(f"/files/{pid}/{pr['final_video']}").status_code == 200
    assert c.get(f"/files/{pid}/../../configs/mock.yaml").status_code == 404

    r = c.patch(f"/api/projects/{pid}/shots/s02", json={"action": "a new action", "camera": pr["shots"][1]["camera"]})
    assert r.json()["changed"] == ["action"]
    c.post(f"/api/projects/{pid}/resume", json={})
    d2 = wait_done(c, pid)
    assert d2["job"]["state"] == "done"
    s = {x["id"]: x for x in d2["project"]["shots"]}
    assert s["s02"]["action"] == "a new action"
    assert s["s01"]["video"] == pr["shots"][0]["video"]

    assert c.post(f"/api/projects/{pid}/shots/s03/reroll").status_code == 200
    d3 = wait_done(c, pid)
    assert {x["id"]: x for x in d3["project"]["shots"]}["s03"]["reroll"] == 1

    assert len(c.get(f"/api/projects/{pid}/trace").json()) > 10
    assert any(p["id"] == pid for p in c.get("/api/projects").json())
    assert c.post("/api/projects", json={"idea": "x", "config": "../etc"}).status_code == 400
