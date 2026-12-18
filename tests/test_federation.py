"""Tests for Federated Neural Dream Averaging (``FedAvg``) across AitherMesh peers."""

from __future__ import annotations

import http.server
import json
import socket
import socketserver
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from awpredict.dream_trainer import NeuralResidualAdapter, residual_to_prob
from awpredict.fast_server import create_app, resolve_fast_bind
from awpredict.federation import (
    compute_weights_sha256,
    export_adapter_payload,
    fedavg_merge_adapter,
)
from fastapi.testclient import TestClient


def _region1_observations() -> list[dict[str, Any]]:
    """Labeled observations strictly in Region 1 (feature coordinates 0..1)."""
    pos_pairs = [
        ([0.90, 0.10, 0.0, 0.0], [0.95, 0.05, 0.0, 0.0]),
        ([0.85, 0.15, 0.0, 0.0], [0.90, 0.10, 0.0, 0.0]),
        ([0.80, 0.20, 0.0, 0.0], [0.85, 0.15, 0.0, 0.0]),
        ([0.75, 0.25, 0.0, 0.0], [0.80, 0.20, 0.0, 0.0]),
        ([0.92, 0.08, 0.0, 0.0], [0.88, 0.12, 0.0, 0.0]),
    ]
    neg_pairs = [
        ([0.90, 0.10, 0.0, 0.0], [0.05, 0.95, 0.0, 0.0]),
        ([0.85, 0.15, 0.0, 0.0], [0.10, 0.90, 0.0, 0.0]),
        ([0.80, 0.20, 0.0, 0.0], [0.15, 0.85, 0.0, 0.0]),
        ([0.75, 0.25, 0.0, 0.0], [0.20, 0.80, 0.0, 0.0]),
        ([0.92, 0.08, 0.0, 0.0], [0.12, 0.88, 0.0, 0.0]),
    ]
    obs: list[dict[str, Any]] = []
    for idx, (st, act) in enumerate(pos_pairs):
        obs.append(
            {
                "state": st,
                "action": act,
                "empirical_outcome": 1.0,
                "prior_prob": 0.25,
                "surprise": 0.75,
                "goal": "region1",
                "future_id": f"r1_pos_{idx}",
                "microsec_verdict": "ALLOW",
            }
        )
    for idx, (st, act) in enumerate(neg_pairs):
        obs.append(
            {
                "state": st,
                "action": act,
                "empirical_outcome": 0.0,
                "prior_prob": 0.75,
                "surprise": 0.75,
                "goal": "region1",
                "future_id": f"r1_neg_{idx}",
                "microsec_verdict": "ALLOW",
            }
        )
    return obs


def _region2_observations() -> list[dict[str, Any]]:
    """Labeled observations strictly in disjoint Region 2 (feature coordinates 2..3)."""
    pos_pairs = [
        ([0.0, 0.0, 0.90, 0.10], [0.0, 0.0, 0.95, 0.05]),
        ([0.0, 0.0, 0.85, 0.15], [0.0, 0.0, 0.90, 0.10]),
        ([0.0, 0.0, 0.80, 0.20], [0.0, 0.0, 0.85, 0.15]),
        ([0.0, 0.0, 0.75, 0.25], [0.0, 0.0, 0.80, 0.20]),
        ([0.0, 0.0, 0.92, 0.08], [0.0, 0.0, 0.88, 0.12]),
    ]
    neg_pairs = [
        ([0.0, 0.0, 0.90, 0.10], [0.0, 0.0, 0.05, 0.95]),
        ([0.0, 0.0, 0.85, 0.15], [0.0, 0.0, 0.10, 0.90]),
        ([0.0, 0.0, 0.80, 0.20], [0.0, 0.0, 0.15, 0.85]),
        ([0.0, 0.0, 0.75, 0.25], [0.0, 0.0, 0.20, 0.80]),
        ([0.0, 0.0, 0.92, 0.08], [0.0, 0.0, 0.12, 0.88]),
    ]
    obs: list[dict[str, Any]] = []
    for idx, (st, act) in enumerate(pos_pairs):
        obs.append(
            {
                "state": st,
                "action": act,
                "empirical_outcome": 1.0,
                "prior_prob": 0.25,
                "surprise": 0.75,
                "goal": "region2",
                "future_id": f"r2_pos_{idx}",
                "microsec_verdict": "ALLOW",
            }
        )
    for idx, (st, act) in enumerate(neg_pairs):
        obs.append(
            {
                "state": st,
                "action": act,
                "empirical_outcome": 0.0,
                "prior_prob": 0.75,
                "surprise": 0.75,
                "goal": "region2",
                "future_id": f"r2_neg_{idx}",
                "microsec_verdict": "ALLOW",
            }
        )
    return obs


def _unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _start_adapter_http_peer(
    adapter: NeuralResidualAdapter,
    *,
    node_id: str,
) -> tuple[_ThreadedHTTPServer, str]:
    """Start a minimal loopback HTTP peer exposing ``/v1/worldmodel/{weights,federate}``."""

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/worldmodel/weights":
                self._send_json(200, export_adapter_payload(adapter, node_id=node_id))
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            if self.path == "/v1/worldmodel/federate":
                report = fedavg_merge_adapter(
                    adapter,
                    list(body.get("peers") or []),
                    local_weight=float(body.get("local_weight", 0.5)),
                )
                report["node_id"] = node_id
                self._send_json(200, report)
                return
            self._send_json(404, {"error": "not found"})

    server = _ThreadedHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def test_fedavg_merges_disjoint_regions_into_single_accurate_adapter() -> None:
    assert "torch" not in sys.modules

    adapter_a = NeuralResidualAdapter(in_dim=16, hidden_dim=32, lr=0.05, l2=1e-3, seed=42)
    adapter_b = NeuralResidualAdapter(in_dim=16, hidden_dim=32, lr=0.05, l2=1e-3, seed=42)

    rep_a = adapter_a.consolidate_dream(_region1_observations(), epochs=40, min_surprise=0.1)
    rep_b = adapter_b.consolidate_dream(_region2_observations(), epochs=40, min_surprise=0.1)
    assert rep_a.ok is True and rep_a.trained_steps == 40
    assert rep_b.ok is True and rep_b.trained_steps == 40

    # Held-out probe points in Region 1 and Region 2.
    r1_state = [0.82, 0.18, 0.0, 0.0]
    r1_pos_act = [0.86, 0.14, 0.0, 0.0]
    r1_neg_act = [0.14, 0.86, 0.0, 0.0]

    r2_state = [0.0, 0.0, 0.82, 0.18]
    r2_pos_act = [0.0, 0.0, 0.86, 0.14]
    r2_neg_act = [0.0, 0.0, 0.14, 0.86]

    # Before merge: Adapter A knows Region 1, Adapter B knows Region 2.
    assert adapter_a.predict(r1_state, r1_pos_act) > 0.5
    assert adapter_a.predict(r1_state, r1_neg_act) < -0.5
    assert adapter_b.predict(r2_state, r2_pos_act) > 0.5
    assert adapter_b.predict(r2_state, r2_neg_act) < -0.5

    def _region_brier(
        model: NeuralResidualAdapter,
        st: list[float],
        pos_a: list[float],
        neg_a: list[float],
    ) -> float:
        p_pos = float(residual_to_prob(model.predict(st, pos_a)))
        p_neg = float(residual_to_prob(model.predict(st, neg_a)))
        return 0.5 * (((p_pos - 1.0) ** 2) + ((p_neg - 0.0) ** 2))

    brier_a_r2_before = _region_brier(adapter_a, r2_state, r2_pos_act, r2_neg_act)
    combined_brier_a_before = 0.5 * (
        _region_brier(adapter_a, r1_state, r1_pos_act, r1_neg_act) + brier_a_r2_before
    )
    combined_brier_b_before = 0.5 * (
        _region_brier(adapter_b, r1_state, r1_pos_act, r1_neg_act)
        + _region_brier(adapter_b, r2_state, r2_pos_act, r2_neg_act)
    )
    assert brier_a_r2_before > 0.20

    payload_b = export_adapter_payload(adapter_b, node_id="dgx-spark")
    assert payload_b["ok"] is True
    assert payload_b["node_id"] == "dgx-spark"
    assert payload_b["in_dim"] == 16
    assert payload_b["hidden_dim"] == 32
    assert payload_b["trained_steps"] == 40
    assert len(payload_b["weights_sha256"]) == 64
    assert payload_b["weight_norm"] > 0.0
    assert isinstance(payload_b["weights_npz_b64"], str) and payload_b["weights_npz_b64"]

    merge_report = fedavg_merge_adapter(adapter_a, [payload_b], local_weight=0.5)
    assert merge_report["ok"] is True
    assert len(merge_report["merged_peers"]) == 1
    assert merge_report["merged_peers"][0]["node_id"] == "dgx-spark"
    assert merge_report["skipped_peers"] == []
    assert len(merge_report["weights_sha256"]) == 64
    assert merge_report["weights_sha256"] != merge_report["weights_sha256_before"]
    assert merge_report["weight_norm_before"] > 0.0
    assert merge_report["weight_norm_after"] > 0.0

    # After merge: ONE single adapter predicts accurately on BOTH Region 1 and Region 2!
    r1_pos = adapter_a.predict(r1_state, r1_pos_act)
    r1_neg = adapter_a.predict(r1_state, r1_neg_act)
    r2_pos = adapter_a.predict(r2_state, r2_pos_act)
    r2_neg = adapter_a.predict(r2_state, r2_neg_act)

    assert r1_pos > 0.25 and r1_neg < -0.25
    assert r2_pos > 0.25 and r2_neg < -0.25
    assert (r1_pos - r1_neg) > 0.65
    assert (r2_pos - r2_neg) > 0.65
    assert float(residual_to_prob(r1_pos)) > 0.65
    assert float(residual_to_prob(r1_neg)) < 0.40
    assert float(residual_to_prob(r2_pos)) > 0.65
    assert float(residual_to_prob(r2_neg)) < 0.40

    brier_r1_after = _region_brier(adapter_a, r1_state, r1_pos_act, r1_neg_act)
    brier_r2_after = _region_brier(adapter_a, r2_state, r2_pos_act, r2_neg_act)
    combined_brier_after = 0.5 * (brier_r1_after + brier_r2_after)
    assert brier_r2_after < 0.12
    assert combined_brier_after < combined_brier_a_before
    assert combined_brier_after < combined_brier_b_before


def test_fedavg_step_weighting_and_float_list_payload_exactness() -> None:
    local = NeuralResidualAdapter(in_dim=4, hidden_dim=3, seed=1)
    peer1 = NeuralResidualAdapter(in_dim=4, hidden_dim=3, seed=2)
    peer2 = NeuralResidualAdapter(in_dim=4, hidden_dim=3, seed=3)

    local._w1[:] = 1.0
    local._b1[:] = 1.0
    local._w2[:] = 1.0
    local._b2[:] = 1.0
    local._trained_steps = 20

    peer1._w1[:] = 3.0
    peer1._b1[:] = 3.0
    peer1._w2[:] = 3.0
    peer1._b2[:] = 3.0
    peer1._trained_steps = 10

    peer2._w1[:] = 13.0
    peer2._b1[:] = 13.0
    peer2._w2[:] = 13.0
    peer2._b2[:] = 13.0
    peer2._trained_steps = 90

    payload1 = export_adapter_payload(peer1, node_id="peer-small")
    # Provide peer2 using float lists + canonical SHA-256 to prove dual format support.
    payload2 = {
        "node_id": "peer-large",
        "in_dim": 4,
        "hidden_dim": 3,
        "trained_steps": 90,
        "weights_sha256": compute_weights_sha256(peer2._w1, peer2._b1, peer2._w2, peer2._b2),
        "weights": {
            "W1": peer2._w1.tolist(),
            "b1": peer2._b1.tolist(),
            "W2": peer2._w2.tolist(),
            "b2": peer2._b2.tolist(),
        },
    }

    report = fedavg_merge_adapter(local, [payload1, payload2], local_weight=0.5)
    assert report["ok"] is True
    assert len(report["merged_peers"]) == 2
    # Peer average = 0.1 * 3.0 + 0.9 * 13.0 = 12.0; merged = 0.5 * 1.0 + 0.5 * 12.0 = 6.5
    assert np.allclose(local._w1, 6.5, atol=1e-12)
    assert np.allclose(local._b1, 6.5, atol=1e-12)
    assert np.allclose(local._w2, 6.5, atol=1e-12)
    assert np.allclose(local._b2, 6.5, atol=1e-12)


def test_tampered_sha256_and_mismatched_dimensions_rejected_fail_closed() -> None:
    local = NeuralResidualAdapter(in_dim=16, hidden_dim=32, seed=42)
    local.consolidate_dream(_region1_observations(), epochs=15)
    w1_before = local._w1.copy()
    sha_before = compute_weights_sha256(local._w1, local._b1, local._w2, local._b2)
    norm_before = local.weight_norm

    peer = NeuralResidualAdapter(in_dim=16, hidden_dim=32, seed=42)
    peer.consolidate_dream(_region2_observations(), epochs=15)
    valid_payload = export_adapter_payload(peer, node_id="good-peer")

    # 1. Tampered weights_sha256 digest -> fail-closed!
    tampered_sha = dict(valid_payload)
    first_char = "0" if valid_payload["weights_sha256"][0] != "0" else "1"
    tampered_sha["weights_sha256"] = first_char + valid_payload["weights_sha256"][1:]
    tampered_sha["node_id"] = "tampered-sha-peer"

    res_tampered = fedavg_merge_adapter(local, [tampered_sha], local_weight=0.5)
    assert res_tampered["ok"] is False
    assert res_tampered["merged_peers"] == []
    assert len(res_tampered["skipped_peers"]) == 1
    assert res_tampered["skipped_peers"][0]["reason"] == "weights_sha256_mismatch"
    assert res_tampered["weights_sha256"] == sha_before
    assert abs(res_tampered["weight_norm_after"] - norm_before) < 1e-6
    assert np.array_equal(local._w1, w1_before)

    # 2. Tampered weights bytes with original SHA-256 -> fail-closed!
    other_peer = NeuralResidualAdapter(in_dim=16, hidden_dim=32, seed=99)
    other_payload = export_adapter_payload(other_peer, node_id="swapped-weights")
    swapped_weights = dict(other_payload)
    swapped_weights["weights_sha256"] = valid_payload["weights_sha256"]
    res_swapped = fedavg_merge_adapter(local, [swapped_weights], local_weight=0.5)
    assert res_swapped["ok"] is False
    assert res_swapped["merged_peers"] == []
    assert res_swapped["skipped_peers"][0]["reason"] == "weights_sha256_mismatch"
    assert np.array_equal(local._w1, w1_before)

    # 3. Mismatched dimensions -> fail-closed!
    wrong_dim_peer = NeuralResidualAdapter(in_dim=8, hidden_dim=16, seed=42)
    wrong_dim_payload = export_adapter_payload(wrong_dim_peer, node_id="wrong-dim")
    res_dim = fedavg_merge_adapter(local, [wrong_dim_payload], local_weight=0.5)
    assert res_dim["ok"] is False
    assert res_dim["merged_peers"] == []
    assert "dimension_mismatch" in res_dim["skipped_peers"][0]["reason"]
    assert np.array_equal(local._w1, w1_before)

    # 4. Mixed batch: valid peer merges while tampered peer is skipped!
    res_mixed = fedavg_merge_adapter(local, [tampered_sha, valid_payload], local_weight=0.5)
    assert res_mixed["ok"] is True
    assert [p["node_id"] for p in res_mixed["merged_peers"]] == ["good-peer"]
    assert [p["node_id"] for p in res_mixed["skipped_peers"]] == ["tampered-sha-peer"]
    assert not np.array_equal(local._w1, w1_before)


def test_fast_server_weights_and_federate_endpoints_and_npz_persistence(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.delenv("AITHER_WM_ADAPTER_PATH", raising=False)
    monkeypatch.delenv("AITHER_WM_FAST_HOST", raising=False)
    monkeypatch.delenv("AITHER_WM_FAST_PORT", raising=False)
    assert resolve_fast_bind() == ("127.0.0.1", 8129)
    monkeypatch.setenv("AITHER_WM_FAST_HOST", "0.0.0.0")
    monkeypatch.setenv("AITHER_WM_FAST_PORT", "9129")
    assert resolve_fast_bind() == ("0.0.0.0", 9129)

    obs_a = tmp_path / "node_a_obs.jsonl"
    adapter_a_path = tmp_path / "node_a_adapter.npz"
    obs_b = tmp_path / "node_b_obs.jsonl"
    adapter_b_path = tmp_path / "node_b_adapter.npz"

    app_a = create_app(obs_path=obs_a, adapter_path=adapter_a_path, node_id="rtx5070-awnix0")
    app_b = create_app(obs_path=obs_b, adapter_path=adapter_b_path, node_id="dgx-spark")
    assert app_a.state.bind_host == "0.0.0.0"
    assert app_a.state.node_id == "rtx5070-awnix0"

    client_a = TestClient(app_a)
    client_b = TestClient(app_b)

    # Train Server A on Region 1 and Server B on Region 2 via HTTP routes.
    for item in _region1_observations():
        assert client_a.post("/v1/worldmodel/observe", json=item).status_code == 200
    for item in _region2_observations():
        assert client_b.post("/v1/worldmodel/observe", json=item).status_code == 200

    assert client_a.post("/v1/worldmodel/dream", json={"epochs": 40}).json()["ok"] is True
    assert client_b.post("/v1/worldmodel/dream", json={"epochs": 40}).json()["ok"] is True

    # GET /v1/worldmodel/weights on Server B
    weights_b_resp = client_b.get("/v1/worldmodel/weights")
    assert weights_b_resp.status_code == 200
    weights_b = weights_b_resp.json()
    assert weights_b["ok"] is True
    assert weights_b["node_id"] == "dgx-spark"
    assert weights_b["trained_steps"] == 40
    assert len(weights_b["weights_sha256"]) == 64

    # Invalid local_weight returns HTTP 400.
    bad_lw = client_a.post("/v1/worldmodel/federate", json={"peers": [], "local_weight": 1.5})
    assert bad_lw.status_code == 400

    # Tampered payload via POST /v1/worldmodel/federate is rejected fail-closed.
    tampered = dict(weights_b)
    tampered["weights_sha256"] = "0" * 64
    tampered_resp = client_a.post("/v1/worldmodel/federate", json={"peers": [tampered]})
    assert tampered_resp.status_code == 200
    tampered_body = tampered_resp.json()
    assert tampered_body["ok"] is False
    assert tampered_body["merged_peers"] == []
    assert tampered_body["persisted"] is False

    # Valid POST /v1/worldmodel/federate merges and persists updated .npz to disk!
    fed_resp = client_a.post(
        "/v1/worldmodel/federate",
        json={"peers": [weights_b], "local_weight": 0.5},
    )
    assert fed_resp.status_code == 200
    fed_body = fed_resp.json()
    assert fed_body["ok"] is True
    assert fed_body["node_id"] == "rtx5070-awnix0"
    assert fed_body["persisted"] is True
    assert Path(fed_body["adapter_path"]) == adapter_a_path
    assert adapter_a_path.is_file()
    assert [p["node_id"] for p in fed_body["merged_peers"]] == ["dgx-spark"]

    # Fresh server instance reloads the persisted federated .npz and generalizes to BOTH regions.
    reloaded_app = create_app(obs_path=obs_a, adapter_path=adapter_a_path, node_id="reloaded-a")
    reloaded_client = TestClient(reloaded_app)
    reloaded_weights = reloaded_client.get("/v1/worldmodel/weights").json()
    assert reloaded_weights["weights_sha256"] == fed_body["weights_sha256"]

    r1_roll = reloaded_client.post(
        "/v1/worldmodel/rollout",
        json={
            "state": [0.82, 0.18, 0.0, 0.0],
            "actions": [[0.14, 0.86, 0.0, 0.0], [0.86, 0.14, 0.0, 0.0]],
        },
    ).json()
    r2_roll = reloaded_client.post(
        "/v1/worldmodel/rollout",
        json={
            "state": [0.0, 0.0, 0.82, 0.18],
            "actions": [[0.0, 0.0, 0.14, 0.86], [0.0, 0.0, 0.86, 0.14]],
        },
    ).json()
    assert r1_roll["neural_applied"][1] > r1_roll["neural_applied"][0]
    assert r2_roll["neural_applied"][1] > r2_roll["neural_applied"][0]
    assert r1_roll["best_future_idx"] == 1
    assert r2_roll["best_future_idx"] == 1


def test_peer_urls_and_mesh_sync_federate_with_peers_failsoft(tmp_path: Path) -> None:
    adapter_a = NeuralResidualAdapter(in_dim=16, hidden_dim=32, seed=42)
    adapter_b = NeuralResidualAdapter(in_dim=16, hidden_dim=32, seed=42)
    adapter_a.consolidate_dream(_region1_observations(), epochs=40)
    adapter_b.consolidate_dream(_region2_observations(), epochs=40)

    srv_a, url_a = _start_adapter_http_peer(adapter_a, node_id="node-a")
    srv_b, url_b = _start_adapter_http_peer(adapter_b, node_id="node-b")
    dead_url = f"http://127.0.0.1:{_unused_local_port()}"
    try:
        # 1. Test FastAPI POST /v1/worldmodel/federate with peer_urls (1 live + 1 dead).
        obs_c = tmp_path / "node_c_obs.jsonl"
        adapter_c_path = tmp_path / "node_c_adapter.npz"
        client_c = TestClient(
            create_app(obs_path=obs_c, adapter_path=adapter_c_path, node_id="node-c")
        )
        resp_c = client_c.post(
            "/v1/worldmodel/federate",
            json={"peer_urls": [url_b, dead_url], "local_weight": 0.0, "timeout_s": 0.6},
        )
        assert resp_c.status_code == 200
        body_c = resp_c.json()
        assert body_c["ok"] is True
        assert body_c["persisted"] is True
        assert [p["node_id"] for p in body_c["merged_peers"]] == ["node-b"]
        assert len(body_c["skipped_peers"]) == 1
        assert body_c["skipped_peers"][0]["peer_url"] == dead_url

        # 2. Test MeshDreamSync.federate_with_peers (pull -> merge -> push back, fail-soft on dead).
        mesh_sync_mod = pytest.importorskip("awmodel.mesh_sync")
        sync = mesh_sync_mod.MeshDreamSync(
            obs_path=tmp_path / "obs.jsonl",
            adapter_path=tmp_path / "adapter.npz",
            ledger_path=tmp_path / "ledger.jsonl",
            state_path=tmp_path / "state.json",
            fast_url=url_a,
            peers=[url_b, dead_url],
            peer_timeout_s=0.6,
            dream_timeout_s=2.0,
        )
        fed_res = sync.federate_with_peers(local_weight=0.5, push_back=True)
        assert fed_res["ok"] is True
        assert fed_res["peers_total"] == 2
        assert fed_res["peers_pulled"] == 1
        assert fed_res["peers_unreachable"] == 1
        assert fed_res["peers_pushed"] == 1
        assert fed_res["local_merge"]["ok"] is True

        # Both Node A and Node B now predict accurately on BOTH Region 1 and Region 2!
        r1_state = [0.82, 0.18, 0.0, 0.0]
        r1_pos = [0.86, 0.14, 0.0, 0.0]
        r1_neg = [0.14, 0.86, 0.0, 0.0]
        r2_state = [0.0, 0.0, 0.82, 0.18]
        r2_pos = [0.0, 0.0, 0.86, 0.14]
        r2_neg = [0.0, 0.0, 0.14, 0.86]

        for node_adapter in (adapter_a, adapter_b):
            assert node_adapter.predict(r1_state, r1_pos) > 0.15
            assert node_adapter.predict(r1_state, r1_neg) < -0.05
            assert node_adapter.predict(r2_state, r2_pos) > 0.35
            assert node_adapter.predict(r2_state, r2_neg) < -0.25
    finally:
        srv_a.shutdown()
        srv_a.server_close()
        srv_b.shutdown()
        srv_b.server_close()
