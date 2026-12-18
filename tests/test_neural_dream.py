"""Tests for pure-NumPy NeuralResidualAdapter and AWWM v2 dream replay consolidation."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from awpredict.dream_trainer import (
    NeuralResidualAdapter,
    encode_state_action,
    residual_to_prob,
)
from awpredict.fast_server import create_app, make_action_key, make_bucket_key
from fastapi.testclient import TestClient


def _build_region_observations() -> list[dict[str, Any]]:
    """Create labeled high-surprise observations across two smooth continuous regions."""
    obs: list[dict[str, Any]] = []
    # Positive region: state[0] high, action[0] > action[1] -> empirical_outcome = 1.0
    pos_pairs = [
        ([0.85, 0.15, 0.20, 0.10], [0.95, 0.05, 0.10, 0.00]),
        ([0.80, 0.20, 0.15, 0.05], [0.90, 0.10, 0.05, 0.00]),
        ([0.75, 0.25, 0.10, 0.10], [0.85, 0.15, 0.10, 0.05]),
        ([0.90, 0.10, 0.25, 0.05], [0.80, 0.20, 0.00, 0.05]),
        ([0.70, 0.30, 0.15, 0.10], [0.75, 0.25, 0.05, 0.05]),
    ]
    # Negative region: state[0] high, action[1] > action[0] -> empirical_outcome = 0.0
    neg_pairs = [
        ([0.85, 0.15, 0.20, 0.10], [0.05, 0.95, 0.10, 0.00]),
        ([0.80, 0.20, 0.15, 0.05], [0.10, 0.90, 0.05, 0.00]),
        ([0.75, 0.25, 0.10, 0.10], [0.15, 0.85, 0.10, 0.05]),
        ([0.90, 0.10, 0.25, 0.05], [0.20, 0.80, 0.00, 0.05]),
        ([0.70, 0.30, 0.15, 0.10], [0.25, 0.75, 0.05, 0.05]),
    ]
    for idx, (st, act) in enumerate(pos_pairs):
        obs.append(
            {
                "state": st,
                "action": act,
                "empirical_outcome": 1.0,
                "prior_prob": 0.25,
                "surprise": 0.75,
                "goal": "harden pipeline",
                "future_id": f"pos_{idx}",
                "microsec_verdict": "ALLOW",
            }
        )
    for idx, (st, act) in enumerate(neg_pairs):
        obs.append(
            {
                "state": st,
                "action": act,
                "empirical_outcome": 0.0,
                "prior_prob": 0.80,
                "surprise": 0.80,
                "goal": "harden pipeline",
                "future_id": f"neg_{idx}",
                "microsec_verdict": "ALLOW",
            }
        )
    return obs


def test_encoder_and_predict_contract_zero_torch() -> None:
    assert "torch" not in sys.modules

    adapter = NeuralResidualAdapter(in_dim=16, hidden_dim=32, lr=0.05, l2=1e-3)
    for state, action in (
        ([], []),
        ([0.5], [1.0, -2.0]),
        ([0.1, 0.2, 0.3, 0.4], [0.9, 0.1, 0.0, 0.0]),
        ([float(i) * 0.1 for i in range(40)], [float(i) * -0.05 for i in range(25)]),
    ):
        feat = encode_state_action(state, action, in_dim=16)
        assert feat.shape == (16,)
        assert all(-1.0 <= float(v) <= 1.0 for v in feat)
        val = adapter.predict(state, action)
        assert -1.5 <= val <= 1.5

    state = [0.8, 0.2, 0.1, 0.0]
    actions = [[0.9, 0.1, 0.0, 0.0], [0.1, 0.9, 0.0, 0.0], [0.5, 0.5, 0.2, 0.1]]
    singles = [adapter.predict(state, act) for act in actions]
    batched = adapter.predict_batch(state, actions)
    assert len(batched) == len(singles)
    for s_val, b_val in zip(singles, batched):
        assert abs(s_val - b_val) < 1e-12

    # Warm up and verify sub-millisecond inference latency (microsecond-scale in NumPy).
    t0 = time.perf_counter()
    for _ in range(200):
        adapter.predict(state, actions[0])
    avg_us = ((time.perf_counter() - t0) / 200.0) * 1e6
    assert avg_us < 250.0, f"expected fast NumPy inference, measured {avg_us:.1f} us"


def test_dream_consolidation_generalizes_to_held_out_unseen_vectors() -> None:
    obs = _build_region_observations()
    seen_buckets = {make_bucket_key(o["state"], o["action"]) for o in obs}
    seen_actions = {make_action_key(o["action"]) for o in obs}

    # Held-out vectors with brand-new state AND brand-new action bucket keys (never observed!).
    held_out_state = [0.62, 0.38, 0.42, 0.28]
    unseen_pos_action = [0.64, 0.36, 0.50, 0.25]
    unseen_neg_action = [0.36, 0.64, 0.50, 0.25]
    assert make_bucket_key(held_out_state, unseen_pos_action) not in seen_buckets
    assert make_bucket_key(held_out_state, unseen_neg_action) not in seen_buckets
    assert make_action_key(unseen_pos_action) not in seen_actions
    assert make_action_key(unseen_neg_action) not in seen_actions

    adapter = NeuralResidualAdapter(in_dim=16, hidden_dim=32, lr=0.05, l2=1e-3)

    held_before_pos = float(residual_to_prob(adapter.predict(held_out_state, unseen_pos_action)))
    held_before_neg = float(residual_to_prob(adapter.predict(held_out_state, unseen_neg_action)))
    held_brier_before = 0.5 * (((held_before_pos - 1.0) ** 2) + ((held_before_neg - 0.0) ** 2))

    report = adapter.consolidate_dream(obs, epochs=30, min_surprise=0.2)
    assert report.ok is True
    assert report.samples_used == len(obs)
    assert report.trained_steps == 30
    assert report.loss_after < report.loss_before
    assert report.brier_after < report.brier_before
    assert report.weight_norm > 0.0
    assert report.latency_ms >= 0.0

    pred_pos = adapter.predict(held_out_state, unseen_pos_action)
    pred_neg = adapter.predict(held_out_state, unseen_neg_action)
    assert pred_pos > pred_neg
    assert pred_pos > 0.25
    assert pred_neg < -0.25

    held_after_pos = float(residual_to_prob(pred_pos))
    held_after_neg = float(residual_to_prob(pred_neg))
    held_brier_after = 0.5 * (((held_after_pos - 1.0) ** 2) + ((held_after_neg - 0.0) ** 2))
    assert held_brier_after < held_brier_before


def test_min_surprise_filtering_and_npz_persistence(tmp_path: Path, monkeypatch: Any) -> None:
    obs = _build_region_observations()
    # Add low-surprise records that should be skipped when min_surprise=0.5.
    obs.append(
        {
            "state": [0.1, 0.1, 0.1, 0.1],
            "action": [0.5, 0.5, 0.0, 0.0],
            "empirical_outcome": 0.5,
            "prior_prob": 0.48,
            "surprise": 0.02,
        }
    )

    adapter_file = tmp_path / "custom_adapter.npz"
    monkeypatch.setenv("AITHER_WM_ADAPTER_PATH", str(adapter_file))

    adapter = NeuralResidualAdapter()
    report = adapter.consolidate_dream(obs, epochs=25, min_surprise=0.5)
    assert report.samples_total == len(obs)
    assert report.samples_used == len(obs) - 1
    assert report.brier_after < report.brier_before

    saved_path = adapter.save()
    assert saved_path == adapter_file
    assert adapter_file.is_file()

    reloaded = NeuralResidualAdapter()
    assert reloaded.trained_steps == 0
    assert reloaded.load() is True
    assert reloaded.trained_steps == adapter.trained_steps
    assert abs(reloaded.weight_norm - adapter.weight_norm) < 1e-9

    probe_s = [0.62, 0.38, 0.42, 0.28]
    probe_a = [0.64, 0.36, 0.50, 0.25]
    assert abs(reloaded.predict(probe_s, probe_a) - adapter.predict(probe_s, probe_a)) < 1e-12


def test_fast_server_dream_endpoint_generalization_and_reload(
    tmp_path: Path, monkeypatch: Any
) -> None:
    obs_file = tmp_path / "wm_observations.jsonl"
    adapter_file = tmp_path / "wm_neural_adapter.npz"
    monkeypatch.setenv("AITHER_WM_ADAPTER_PATH", str(adapter_file))

    client = TestClient(create_app(obs_path=obs_file))

    # Empty dream is safe and does not fail.
    empty_dream = client.post("/v1/worldmodel/dream", json={"epochs": 10, "min_surprise": 0.0})
    assert empty_dream.status_code == 200
    assert empty_dream.json()["samples_used"] == 0
    assert empty_dream.json()["persisted"] is False

    # Invalid dream params return HTTP 400.
    assert client.post("/v1/worldmodel/dream", json={"epochs": 0}).status_code == 400
    assert client.post("/v1/worldmodel/dream", json={"min_surprise": -0.1}).status_code == 400

    # Observe labeled high-surprise trajectories.
    obs = _build_region_observations()
    for item in obs:
        resp = client.post("/v1/worldmodel/observe", json=item)
        assert resp.status_code == 200
        assert resp.json()["ok"] is True

    # Verify calibration before dream shows untrained neural_adapter.
    cal_before = client.get("/v1/worldmodel/calibration").json()
    assert "neural_adapter" in cal_before
    assert cal_before["neural_adapter"]["trained_steps"] == 0
    assert cal_before["neural_adapter"]["adapter_path"] == str(adapter_file)

    # Trigger neural dream consolidation.
    dream_resp = client.post("/v1/worldmodel/dream", json={"epochs": 30, "min_surprise": 0.1})
    assert dream_resp.status_code == 200
    dream_body = dream_resp.json()
    assert dream_body["ok"] is True
    assert dream_body["samples_used"] == len(obs)
    assert dream_body["loss_after"] < dream_body["loss_before"]
    assert dream_body["brier_after"] < dream_body["brier_before"]
    assert dream_body["weight_norm"] > 0.0
    assert dream_body["persisted"] is True
    assert Path(dream_body["adapter_path"]) == adapter_file
    assert adapter_file.is_file()

    # Calibration reflects trained neural adapter.
    cal_after = client.get("/v1/worldmodel/calibration").json()
    na = cal_after["neural_adapter"]
    assert na["trained_steps"] == 30
    assert na["weight_norm"] > 0.0
    assert abs(na["last_loss_after"] - dream_body["loss_after"]) < 1e-6
    assert na["adapter_path"] == str(adapter_file)

    # Rollout on held-out unseen vectors (equal action energy, brand-new bucket & action keys!).
    unseen_state = [0.62, 0.38, 0.42, 0.28]
    unseen_neg = [0.36, 0.64, 0.50, 0.25]
    unseen_pos = [0.64, 0.36, 0.50, 0.25]
    assert make_bucket_key(unseen_state, unseen_neg) not in cal_after["active_buckets"]
    assert make_bucket_key(unseen_state, unseen_pos) not in cal_after["active_buckets"]

    roll = client.post(
        "/v1/worldmodel/rollout",
        json={
            "state": unseen_state,
            "actions": [unseen_neg, unseen_pos],
            "horizon": 4,
            "num_modes": 4,
            "risk_mode": "cvar",
            "cvar_alpha": 0.25,
        },
    )
    assert roll.status_code == 200
    roll_data = roll.json()
    assert "neural_applied" in roll_data
    assert len(roll_data["neural_applied"]) == 2
    # Both unseen vectors get the exact same bucket fallback calibration,
    # so the neural residual adapter alone separates positive from negative!
    assert abs(roll_data["calibration_applied"][0] - roll_data["calibration_applied"][1]) < 1e-6
    assert roll_data["neural_applied"][1] > roll_data["neural_applied"][0]
    assert roll_data["cvar_scores"][1] > roll_data["cvar_scores"][0]
    assert roll_data["best_future_idx"] == 1

    # Fresh server instance reloads the persisted .npz automatically and matches exactly.
    fresh_client = TestClient(create_app(obs_path=obs_file))
    fresh_cal = fresh_client.get("/v1/worldmodel/calibration").json()
    assert fresh_cal["neural_adapter"]["trained_steps"] == 30
    assert abs(fresh_cal["neural_adapter"]["weight_norm"] - na["weight_norm"]) < 1e-6

    fresh_roll = fresh_client.post(
        "/v1/worldmodel/rollout",
        json={
            "state": unseen_state,
            "actions": [unseen_neg, unseen_pos],
            "horizon": 4,
            "num_modes": 4,
            "risk_mode": "cvar",
            "cvar_alpha": 0.25,
        },
    ).json()
    assert fresh_roll["neural_applied"] == roll_data["neural_applied"]
    assert fresh_roll["cvar_scores"] == roll_data["cvar_scores"]
    assert fresh_roll["best_future_idx"] == 1
