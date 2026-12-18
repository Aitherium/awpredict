"""Tests for AWWM v2 online world-model observation and residual calibration."""

from __future__ import annotations

import http.server
import json
import socketserver
import threading
from pathlib import Path
from typing import Any

import pytest
from awpredict.fast_server import create_app, make_bucket_key
from fastapi.testclient import TestClient


def test_failed_observation_lowers_rollout_cvar_vs_passing_observation(tmp_path: Path) -> None:
    obs_file = tmp_path / "wm_observations.jsonl"
    client = TestClient(create_app(obs_path=obs_file))

    state = [0.5, 0.25, 0.1, 0.0]
    action_fail = [0.2, 0.8, 0.0, 0.0]
    action_pass = [0.8, 0.2, 0.0, 0.0]

    base_resp = client.post(
        "/v1/worldmodel/rollout",
        json={
            "state": state,
            "actions": [action_fail, action_pass],
            "horizon": 4,
            "num_modes": 4,
            "risk_mode": "cvar",
            "cvar_alpha": 0.25,
        },
    )
    assert base_resp.status_code == 200
    base_data = base_resp.json()
    base_cvar = base_data["cvar_scores"]
    assert len(base_cvar) == 2
    assert abs(base_cvar[0] - base_cvar[1]) < 1e-6

    obs_fail = client.post(
        "/v1/worldmodel/observe",
        json={
            "state": state,
            "action": action_fail,
            "empirical_outcome": 0.0,
            "prior_prob": 0.8,
            "surprise": 0.8,
            "goal": "stabilize deploy",
            "future_id": "cand_fail",
            "microsec_verdict": "ALLOW",
        },
    )
    assert obs_fail.status_code == 200
    assert obs_fail.json()["ok"] is True
    assert obs_fail.json()["bucket_adjustment"] < 0.0

    obs_pass = client.post(
        "/v1/worldmodel/observe",
        json={
            "state": state,
            "action": action_pass,
            "empirical_outcome": 1.0,
            "prior_prob": 0.3,
            "surprise": 0.7,
            "goal": "stabilize deploy",
            "future_id": "cand_pass",
            "microsec_verdict": "ALLOW",
        },
    )
    assert obs_pass.status_code == 200
    assert obs_pass.json()["ok"] is True
    assert obs_pass.json()["bucket_adjustment"] > 0.0

    after_resp = client.post(
        "/v1/worldmodel/rollout",
        json={
            "state": state,
            "actions": [action_fail, action_pass],
            "horizon": 4,
            "num_modes": 4,
            "risk_mode": "cvar",
            "cvar_alpha": 0.25,
        },
    )
    assert after_resp.status_code == 200
    after_data = after_resp.json()
    after_cvar = after_data["cvar_scores"]

    assert after_cvar[0] < base_cvar[0]
    assert after_cvar[1] > base_cvar[1]
    assert after_cvar[0] < after_cvar[1]
    assert after_data["best_future_idx"] == 1
    assert after_data["best_idx"] == 1


def test_calibration_endpoint_reports_counts_surprise_and_env_path(
    tmp_path: Path, monkeypatch: Any
) -> None:
    obs_file = tmp_path / "custom_env_obs.jsonl"
    monkeypatch.setenv("AITHER_WM_OBS_PATH", str(obs_file))
    client = TestClient(create_app())

    init_cal = client.get("/v1/worldmodel/calibration")
    assert init_cal.status_code == 200
    init_body = init_cal.json()
    assert init_body["ok"] is True
    assert init_body["observation_count"] == 0
    assert init_body["mean_surprise"] == 0.0
    assert init_body["bucket_count"] == 0

    state = [0.25, 0.5, 0.0, 0.0]
    act_a = [1.0, 0.0, 0.0, 0.0]
    act_b = [0.0, 1.0, 0.0, 0.0]

    r1 = client.post(
        "/v1/worldmodel/observe",
        json={
            "state": state,
            "action": act_a,
            "empirical_outcome": 0.0,
            "prior_prob": 0.8,
            "surprise": 0.8,
            "goal": "patch router",
            "future_id": "fut_a",
        },
    )
    assert r1.status_code == 200
    r2 = client.post(
        "/v1/worldmodel/observe",
        json={
            "state": state,
            "action": act_b,
            "empirical_outcome": 1.0,
            "prior_prob": 0.8,
            "surprise": 0.2,
            "goal": "patch router",
            "future_id": "fut_b",
        },
    )
    assert r2.status_code == 200

    cal_resp = client.get("/v1/worldmodel/calibration")
    assert cal_resp.status_code == 200
    cal = cal_resp.json()
    assert cal["observation_count"] == 2
    assert abs(cal["mean_surprise"] - 0.5) < 1e-5
    assert cal["bucket_count"] == 2
    assert cal["obs_path"] == str(obs_file)

    key_a = make_bucket_key(state, act_a)
    key_b = make_bucket_key(state, act_b)
    assert cal["active_buckets"][key_a]["adjustment"] < 0.0
    assert cal["active_buckets"][key_b]["adjustment"] > 0.0

    lines = [ln for ln in obs_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    parsed = [json.loads(ln) for ln in lines]
    assert parsed[0]["future_id"] == "fut_a"
    assert parsed[1]["future_id"] == "fut_b"


def test_calibration_persists_across_restart(tmp_path: Path) -> None:
    obs_file = tmp_path / "restart_obs.jsonl"
    state = [0.4, 0.4, 0.2, 0.1]
    action = [0.5, 0.5, 0.0, 0.0]

    client1 = TestClient(create_app(obs_path=obs_file))
    client1.post(
        "/v1/worldmodel/observe",
        json={
            "state": state,
            "action": action,
            "empirical_outcome": 0.0,
            "prior_prob": 0.75,
            "surprise": 0.75,
            "goal": "restart persistence",
            "future_id": "fut_persist",
        },
    )
    roll1 = client1.post(
        "/v1/worldmodel/rollout",
        json={"state": state, "actions": [action], "risk_mode": "cvar"},
    ).json()

    client2 = TestClient(create_app(obs_path=obs_file))
    cal2 = client2.get("/v1/worldmodel/calibration").json()
    assert cal2["observation_count"] == 1
    assert abs(cal2["mean_surprise"] - 0.75) < 1e-5

    roll2 = client2.post(
        "/v1/worldmodel/rollout",
        json={"state": state, "actions": [action], "risk_mode": "cvar"},
    ).json()
    assert abs(roll2["cvar_scores"][0] - roll1["cvar_scores"][0]) < 1e-6


def test_validation_and_microsec_block_penalty(tmp_path: Path) -> None:
    client = TestClient(create_app(obs_path=tmp_path / "val_obs.jsonl"))
    state = [0.5, 0.5, 0.0, 0.0]
    act_allow_fail = [0.25, 0.75, 0.0, 0.0]
    act_block_fail = [0.75, 0.25, 0.0, 0.0]

    bad_obs = client.post(
        "/v1/worldmodel/observe",
        json={
            "state": state,
            "action": act_allow_fail,
            "empirical_outcome": 1.5,
            "prior_prob": 0.5,
            "surprise": 0.5,
        },
    )
    assert bad_obs.status_code == 400

    for bad_rollout in (
        {"batch": 4, "horizon": 2, "risk_mode": "invalid"},
        {"batch": 4, "horizon": 2, "cvar_alpha": 0.0},
        {"batch": 5, "horizon": 2, "num_modes": 2},
    ):
        resp = client.post("/v1/worldmodel/rollout", json=bad_rollout)
        assert resp.status_code == 400

    r_allow = client.post(
        "/v1/worldmodel/observe",
        json={
            "state": state,
            "action": act_allow_fail,
            "empirical_outcome": 0.0,
            "prior_prob": 0.5,
            "surprise": 0.5,
            "microsec_verdict": "ALLOW",
        },
    ).json()
    r_block = client.post(
        "/v1/worldmodel/observe",
        json={
            "state": state,
            "action": act_block_fail,
            "empirical_outcome": 0.0,
            "prior_prob": 0.5,
            "surprise": 0.5,
            "microsec_verdict": "BLOCK",
        },
    ).json()
    assert r_block["bucket_adjustment"] < r_allow["bucket_adjustment"]


def test_unified_world_model_observe_roundtrip_and_offline_failsoft(tmp_path: Path) -> None:
    obs_file = tmp_path / "u_obs.jsonl"
    tc = TestClient(create_app(obs_path=obs_file))

    class _BridgeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            resp = tc.get(self.path)
            raw = resp.content
            self.send_response(resp.status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            resp = tc.post(self.path, content=body, headers={"Content-Type": "application/json"})
            raw = resp.content
            self.send_response(resp.status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with socketserver.TCPServer(("127.0.0.1", 0), _BridgeHandler) as srv:
        unified_cls = pytest.importorskip("awmodel.unified").UnifiedWorldModel
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            wm = unified_cls(
                fast_url=f"http://127.0.0.1:{port}",
                journal_url="",
                timeout_s=2.0,
            )
            state = [0.5, 0.5, 0.2, 0.1]
            act_bad = [0.2, 0.8, 0.0, 0.0]
            act_good = [0.8, 0.2, 0.0, 0.0]

            before = wm.imagine(state, [act_bad, act_good], horizon=4, num_modes=4)
            assert before.ok is True
            assert before.plane == "awwm_v2_fast"

            res_bad = wm.observe(
                state,
                act_bad,
                0.0,
                prior_prob=0.8,
                surprise=0.8,
                goal="verify loop",
                future_id="cand_bad",
                microsec_verdict="ALLOW",
            )
            assert res_bad["ok"] is True
            assert res_bad["observation_count"] == 1

            res_good = wm.observe(
                state,
                act_good,
                1.0,
                prior_prob=0.4,
                surprise=0.6,
                goal="verify loop",
                future_id="cand_good",
                microsec_verdict="ALLOW",
            )
            assert res_good["ok"] is True
            assert res_good["observation_count"] == 2

            after = wm.imagine(state, [act_bad, act_good], horizon=4, num_modes=4)
            assert after.ok is True
            assert after.plane == "awwm_v2_fast"
            assert after.cvar_scores[0] < before.cvar_scores[0]
            assert after.cvar_scores[1] > before.cvar_scores[1]
            assert after.best_idx == 1
        finally:
            srv.shutdown()

    offline_wm = unified_cls(fast_url="http://127.0.0.1:1", journal_url="", timeout_s=0.05)
    offline_res = offline_wm.observe([0.1, 0.2], [0.3, 0.4], 0.0, prior_prob=0.5, surprise=0.5)
    assert offline_res["ok"] is False
    assert offline_res["offline"] is True
