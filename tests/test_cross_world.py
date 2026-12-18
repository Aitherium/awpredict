"""Cross-world contract tests for Milestone M4 (F9, F10, F11)."""

from __future__ import annotations

import http.server
import importlib.util
import json
import random
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from awpredict import viz
from awpredict.adapters import worldengine
from awpredict.adapters.arc_bridge import (
    ArcEnvBridge,
    ArcObsAdapter,
    ArcRecordingEnv,
    ArcWorldModelBridge,
    format_arc_action,
    parse_arc_grid,
)
from awpredict.adapters.code_world import CodeWorldAdapter
from awpredict.adapters.obs_adapter import ObsAdapter, encode_obs
from awpredict.adapters.pusht import PushTEnv
from awpredict.adapters.routing_env import RoutingEnv, RoutingStep
from awpredict.contracts import EnvironmentAdapter, WorldModel, conforms
from awpredict.core.continuous_jepa import ContinuousJEPAWorldModel
from awpredict.training.online import OnlineLRController

WorldEngineAdapter = worldengine.WorldEngineAdapter
WorldEngineUnavailableError = worldengine.WorldEngineUnavailableError

_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_NUMPY = importlib.util.find_spec("numpy") is not None
_AWDK_DIR = Path(__file__).resolve().parents[4] / "awdk"


def _unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_m4_modules_defer_heavy_imports() -> None:
    script = (
        "import json, sys\n"
        "from awpredict.adapters import arc_bridge, pusht, worldengine\n"
        "from awpredict.core import continuous_jepa\n"
        "print(json.dumps({\n"
        "  'torch': 'torch' in sys.modules,\n"
        "  'numpy': 'numpy' in sys.modules,\n"
        "  'httpx': 'httpx' in sys.modules,\n"
        "  'arc_agi': 'arc_agi' in sys.modules,\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    flags = json.loads(proc.stdout.strip())
    assert flags == {"torch": False, "numpy": False, "httpx": False, "arc_agi": False}


def test_parse_arc_grid_and_format_arc_action() -> None:
    assert parse_arc_grid(None) is None
    assert parse_arc_grid("<none>") is None
    assert parse_arc_grid("012|34a") == [[0, 1, 2], [3, 4, 10]]
    assert parse_arc_grid("0, 10, 15|1, 2, 3") == [[0, 10, 15], [1, 2, 3]]
    assert parse_arc_grid("[[1,2],[3,4]]") == [[1, 2], [3, 4]]
    assert parse_arc_grid({"frame": [[[5, 6], [7, 8]]]}) == [[5, 6], [7, 8]]

    assert format_arc_action(0) == "RESET"
    assert format_arc_action(3) == "ACTION3"
    assert format_arc_action(("ACTION6", 12, 34)) == "ACTION6(12,34)"
    assert format_arc_action({"id": 6, "x": 5, "y": 9}) == "ACTION6(5,9)"


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_NUMPY), reason="torch/numpy required")
def test_arc_recording_and_local_bridge_full_contract(tmp_path: Path) -> None:
    rec = tmp_path / "demo.recording.jsonl"
    grid0 = [[0] * 16 for _ in range(16)]
    grid0[4][4] = 1
    lines: List[Dict[str, Any]] = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "data": {
                "game_id": "demo-01",
                "frame": [grid0],
                "state": "NOT_FINISHED",
                "levels_completed": 0,
                "action_input": {"id": 0, "data": {}},
                "available_actions": [1, 2, 6],
            },
        },
        {"timestamp": "2026-01-01T00:00:01Z", "data": {"tokens": 12, "assistant": "ignore"}},
    ]
    for step_idx in range(1, 10):
        g = [[0] * 16 for _ in range(16)]
        g[4][(4 + step_idx) % 16] = 1
        lines.append(
            {
                "timestamp": f"2026-01-01T00:00:{step_idx + 1:02d}Z",
                "data": {
                    "game_id": "demo-01",
                    "frame": [g],
                    "state": "WIN" if step_idx == 9 else "NOT_FINISHED",
                    "levels_completed": 1 if step_idx == 9 else 0,
                    "action_input": {"id": 1, "data": {}},
                    "available_actions": [1, 2, 6],
                },
            }
        )
    rec.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")

    env = ArcRecordingEnv(str(rec))
    assert conforms(env, EnvironmentAdapter) == []
    assert env.domain == "arc:demo-01"
    assert len(env) == 10

    obs_ad = ArcObsAdapter()
    assert conforms(obs_ad, ObsAdapter) == []

    wm = ArcWorldModelBridge(backend="local", grid=16, device="cpu", seed=0)
    assert conforms(wm, WorldModel) == []
    assert wm.ok is True

    z0 = encode_obs(wm._model, obs_ad, "0123|4567")
    assert z0 is not None

    cur = env.reset()
    for _ in range(9):
        act = env.recorded_action()
        z = wm.encode(cur)
        z_pred = wm.predict(z, act)
        assert z is not None and z_pred is not None
        nxt, rew, done, info = env.step(act)
        s = wm.surprise(cur, act, nxt)
        assert isinstance(s, float)
        wm.observe(cur, act, nxt, game=env.domain)
        cur = nxt
    tr = wm.train_step()
    assert tr is not None
    assert len(wm.plan(cur, horizon=3, iters=2)) == 3

    ckpt = tmp_path / "arc_bridge.ckpt"
    assert wm.save(str(ckpt)) is True
    assert wm.load(str(ckpt)) is True
    assert wm.load(str(tmp_path / "missing.ckpt")) is False


def test_arc_env_bridge_preserves_raw_grid_on_string_adapter() -> None:
    class StringArcAdapter:
        domain = "arc:strtest"

        def observe(self, env_state: Any = None) -> str:
            del env_state
            return "012|345"

        def raw_grid(self) -> List[List[int]]:
            return [[0, 1, 10], [3, 4, 15]]

        def actions(self) -> List[int]:
            return [1, 2]

        def step(self, action: Any):
            del action
            return "01a|34f", 0.0, False, {"ok": True}

    bridged = ArcEnvBridge(StringArcAdapter())
    assert conforms(bridged, EnvironmentAdapter) == []
    assert bridged.observe() == [[0, 1, 10], [3, 4, 15]]
    nxt, _, _, _ = bridged.step(1)
    assert nxt == [[0, 1, 10], [3, 4, 15]]


def test_arc_world_model_remote_protocol_via_mock_http(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                body = json.dumps({"ok": True, "service": "mock-wm"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n).decode("utf-8")
            payload = json.loads(raw) if raw else {}
            if self.path == "/encode":
                resp = {"z": [0.1, 0.2, 0.3, 0.4]}
            elif self.path == "/predict":
                resp = {"z_hat": [x + 0.05 for x in payload["z"]]}
            elif self.path == "/surprise":
                resp = {"surprise": 0.125}
            elif self.path == "/plan_curious":
                resp = {
                    "actions": ["ACTION1", "ACTION2"],
                    "reward": 0.5,
                    "per_action_reward": [0.2, 0.3],
                }
            elif self.path == "/observe":
                resp = {"buffered": True, "status": "ok"}
            elif self.path == "/train":
                resp = {"result": {"loss": 0.1, "step": 1}}
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("AWPREDICT_WM_SNI", "mock-sni.local")
        wm = ArcWorldModelBridge(backend="remote", url=f"http://127.0.0.1:{port}", token="tok")
        assert conforms(wm, WorldModel) == []
        assert wm.ok is True
        z = wm.encode([[0, 1], [2, 3]])
        assert z == [0.1, 0.2, 0.3, 0.4]
        z_hat = wm.predict(z, 1)
        assert z_hat == [
            pytest.approx(0.15),
            pytest.approx(0.25),
            pytest.approx(0.35),
            pytest.approx(0.45),
        ]
        assert wm.surprise("01|23", 1, "10|23") == pytest.approx(0.125)
        assert wm.plan("01|23", horizon=2, iters=2) == ["ACTION1", "ACTION2"]
        assert wm.observe("01|23", 1, "10|23") == "ok"
        assert wm.train_step() == {"loss": 0.1, "step": 1}
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_NUMPY), reason="torch/numpy required")
def test_pusht_and_continuous_jepa_learn_and_plan(tmp_path: Path) -> None:
    env = PushTEnv(max_steps=40, action_scale=0.08, seed=7)
    assert conforms(env, EnvironmentAdapter) == []
    obs0 = env.reset(
        seed=7,
        agent_pos=[0.50, 0.25],
        block_pos=[0.50, 0.44],
        block_angle=0.0,
        target_pos=[0.50, 0.50],
        target_angle=0.0,
    )
    assert len(obs0) == 10
    assert len(env.actions()) == 9

    # Pushing upward moves the T-block closer to target and increases IoU
    iou_before = env.compute_iou()
    for _ in range(3):
        obs_after, _, _, info = env.step([0.0, 0.06])
    assert info["contact"] is True
    assert info["iou"] > iou_before
    assert obs_after[3] > obs0[3]

    wm = ContinuousJEPAWorldModel(
        obs_dim=10,
        action_dim=2,
        latent_dim=32,
        hidden_dim=64,
        sig_lambda=0.05,
        lr=1e-3,
        batch_size=32,
        cem_horizon=5,
        cem_iters=8,
        cem_samples=64,
        cem_elites=8,
        action_low=-0.08,
        action_high=0.08,
        device="cpu",
        seed=0,
    )
    assert conforms(wm, WorldModel) == []
    assert wm.ok is True
    ctrl = OnlineLRController(wm, enabled=True)

    rng = random.Random(12)
    for ep in range(15):
        o = env.reset(seed=50 + ep)
        for _ in range(25):
            a = [rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08)]
            no, _, d, _ = env.step(a)
            assert wm.observe(o, a, no) is True
            o = no
            if d:
                break

    hold_o = [env.reset(seed=99, agent_pos=[0.5, 0.3], block_pos=[0.5, 0.44], block_angle=0.0)]
    hold_a: List[List[float]] = []
    for _ in range(8):
        act = [0.0, 0.04]
        no, _, _, _ = env.step(act)
        hold_a.append(act)
        hold_o.append(no)

    pre_sup = sum(wm.surprise(hold_o[i], hold_a[i], hold_o[i + 1]) or 0.0 for i in range(8)) / 8.0
    for _ in range(120):
        m = wm.train_step()
        assert m is not None and "mse" in m
        adj = ctrl.after_step(m)
        assert adj is not None and "lr" in adj
    post_sup = sum(wm.surprise(hold_o[i], hold_a[i], hold_o[i + 1]) or 0.0 for i in range(8)) / 8.0
    assert post_sup < pre_sup

    rep = viz.dream_report(wm, hold_o, hold_a, steps=6)
    assert rep["ok"] is True
    assert rep["rollout"]["beats_copy_last"] is True
    assert rep["rollout"]["model_mean"] < rep["rollout"]["copy_last_mean"]
    assert "<html" in viz.render_html(rep).lower()

    plan_acts = wm.plan(hold_o[0], goal=hold_o[-1], horizon=5, iters=6)
    assert len(plan_acts) == 5 and all(len(a) == 2 for a in plan_acts)

    ckpt = tmp_path / "cjepa.pt"
    assert wm.save(str(ckpt)) is True
    wm2 = ContinuousJEPAWorldModel(
        obs_dim=10, action_dim=2, latent_dim=32, hidden_dim=64, device="cpu"
    )
    assert wm2.load(str(ckpt)) is True
    assert wm2.step == wm.step
    assert wm2.load(str(tmp_path / "missing.pt")) is False


def test_worldengine_adapter_fails_loudly_and_speaks_mock_http() -> None:
    dead_port = _unused_port()
    with pytest.raises(WorldEngineUnavailableError):
        WorldEngineAdapter(
            backend="awwe_http", base_url=f"http://127.0.0.1:{dead_port}", strict=True
        )

    soft = WorldEngineAdapter(
        backend="awwe_http",
        base_url=f"http://127.0.0.1:{dead_port}",
        strict=False,
    )
    assert soft.ok is False

    class _WeHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/v1/plane1/status":
                resp = {
                    "ok": True,
                    "cartridges": {"worldengine": {"so_present": True, "plan_present": True}},
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(resp).encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n).decode("utf-8")
            payload = json.loads(raw) if raw else {}
            if self.path == "/v1/worldengine/step":
                poses = payload["poses"]
                vels = payload["vels"]
                poses[0][0][0] += 0.05
                vels[0][0][0] = 0.2
                resp = {
                    "next_poses": poses,
                    "next_vels": vels,
                    "ground_contacts": 0,
                    "capsule_collisions": 1,
                    "latency_ms": 0.9,
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(resp).encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    srv = http.server.HTTPServer(("127.0.0.1", 0), _WeHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        env = WorldEngineAdapter(
            backend="awwe_http", base_url=f"http://127.0.0.1:{port}", strict=True
        )
        assert conforms(env, EnvironmentAdapter) == []
        obs0 = env.reset()
        assert len(obs0) == 39
        obs1, rew, done, info = env.step(env.actions()[1])
        assert len(obs1) == 39 and obs1[0] != obs0[0]
        assert isinstance(rew, float) and done is False
        assert info["backend"] == "awwe_http"
    finally:
        srv.shutdown()
        srv.server_close()


def test_code_world_backward_compat_and_probe_mode() -> None:
    legacy = CodeWorldAdapter()
    assert conforms(legacy, EnvironmentAdapter) == []
    with pytest.raises(NotImplementedError):
        legacy.step("focus_landmark_a")

    state = {
        "landmarks": [
            {"id": "a", "name": "auth", "purpose": "login", "rank": 10, "files": ["a.py"]}
        ],
        "chunks": [
            {
                "id": "c1",
                "name": "check_pw",
                "chunk_type": "func",
                "calls": [],
                "called_by": [],
                "complexity": 5,
            }
        ],
    }
    probe = CodeWorldAdapter(initial_state=state, probe_mode=True)
    assert conforms(probe, EnvironmentAdapter) == []
    obs0 = probe.observe()
    assert len(obs0) == 768
    acts = list(probe.actions())
    assert "focus_landmark_a" in acts and "traverse_chunk_c1" in acts
    obs1, rew, done, info = probe.step("focus_landmark_a")
    obs1_again, _, _, _ = probe.step("focus_landmark_a")
    assert obs1 == obs1_again and obs1 != obs0
    assert rew == 0.0 and done is False and info["mode"] == "probe"

    steps = [
        RoutingStep(ubatch=i, tag=0, layers={0: frozenset({i % 2})}, stream=0) for i in range(4)
    ]
    renv = RoutingEnv(steps=steps, n_layer=1, n_expert=2, keep=1)
    assert conforms(renv, EnvironmentAdapter) == []


@pytest.mark.skipif(not (_HAS_NUMPY and _AWDK_DIR.is_dir()), reason="numpy and awdk required")
def test_arc_gateway_16color_roundtrip_and_bridge_step(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("yaml")
    monkeypatch.syspath_prepend(str(_AWDK_DIR))
    from adk.packs.arc_world.adapter import ArcGatewayAdapter

    class _StubHttp:
        def post(self, url: str, body: Dict[str, Any]) -> Dict[str, Any]:
            del body
            g = [[0, 10, 15], [11, 12, 14]] if "RESET" in url else [[1, 13, 15], [10, 12, 0]]
            return {
                "game_id": "ls20",
                "guid": "g1",
                "state": "NOT_FINISHED",
                "frame": [g],
                "available_actions": [1],
            }

        def close(self) -> None:
            pass

    gw = ArcGatewayAdapter("ls20", submit=False, _http=_StubHttp())
    assert gw.observe() == "0af|bce"
    assert parse_arc_grid(gw.observe()) == [[0, 10, 15], [11, 12, 14]]
    tok = ArcObsAdapter().token_grid(gw.observe())
    assert tok is not None and tok.tolist() == [[0, 10, 15], [11, 12, 14]]

    # Out-of-range (>15) falls back to comma-separated serialization
    assert ArcGatewayAdapter._grid_str([[0, 16], [1, 2]]) == "0,16|1,2"
    assert parse_arc_grid("0,16|1,2") == [[0, 16], [1, 2]]

    bridge = ArcEnvBridge(gw)
    nxt, _, _, _ = bridge.step(1)
    assert nxt == [[1, 13, 15], [10, 12, 0]]

    # ArcEnvBridge.step checks raw_grid() BEFORE parse_arc_grid(nxt)
    class _RawPriorityAdapter:
        domain = "arc:prio"

        def observe(self) -> str:
            return "000|000"

        def raw_grid(self) -> List[List[int]]:
            return [[1, 13, 15], [10, 12, 0]]

        def actions(self) -> List[int]:
            return [1]

        def step(self, action: Any):
            del action
            return "000|000", 0.0, False, {}

    prio_nxt, _, _, _ = ArcEnvBridge(_RawPriorityAdapter()).step(1)
    assert prio_nxt == [[1, 13, 15], [10, 12, 0]]


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_NUMPY), reason="torch/numpy required")
def test_arc_world_model_bridge_load_preserves_device_and_train_steps(tmp_path: Path) -> None:
    w1 = ArcWorldModelBridge(backend="local", grid=8, device="cpu", seed=1)
    ckpt = tmp_path / "arc_cpu.ckpt"
    assert w1.save(str(ckpt)) is True

    w2 = ArcWorldModelBridge(backend="local", grid=8, device="cpu", seed=2)
    assert w2.load(str(ckpt)) is True
    z = w2.encode([[0] * 8 for _ in range(8)])
    assert z is not None and z.device.type == "cpu"

    class _StepCounterModel:
        ok = True
        device = "cpu"

        def __init__(self) -> None:
            self.calls = 0

        def train_step(self) -> Optional[Dict[str, Any]]:
            self.calls += 1
            return {"step": self.calls}

    counter = _StepCounterModel()
    wb = ArcWorldModelBridge(backend="local", local_model=counter)
    res = wb.train_step(steps=4)
    assert counter.calls == 4
    assert res == {"step": 4}


def test_arc_world_model_remote_not_ok_short_circuits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wm = ArcWorldModelBridge(backend="remote", url="http://127.0.0.1:1", timeout_s=5.0)
    assert wm.ok is False

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"unexpected HTTP call when ok=False: {args} {kwargs}")

    monkeypatch.setattr(wm, "_remote_request", _boom)
    assert wm.encode([[0, 1], [2, 3]]) is None
    assert wm.predict([0.1, 0.2], 1) is None
    assert wm.surprise([[0, 1], [2, 3]], 1, [[1, 0], [2, 3]]) is None
    assert wm.plan([[0, 1], [2, 3]]) == []
    assert wm.plan([[0, 1], [2, 3]], goal_obs=[[1, 0], [2, 3]]) == []
    assert wm.observe([[0, 1], [2, 3]], 1, [[1, 0], [2, 3]]) == "error:remote"
    assert wm.train_step() is None
    assert wm.save(str(tmp_path / "ignored.ckpt")) is False


@pytest.mark.skipif(not (_HAS_TORCH and _HAS_NUMPY), reason="torch/numpy required")
def test_pusht_and_continuous_jepa_reject_nonfinite_inputs() -> None:
    import torch

    env = PushTEnv(seed=1)
    obs_before = env.observe()
    for bad_action in ([float("nan"), 0.0], [0.0, float("inf")], [float("-inf"), 0.0]):
        with pytest.raises(ValueError, match="finite"):
            env.step(bad_action)
    assert env.observe() == obs_before

    wm = ContinuousJEPAWorldModel(obs_dim=10, action_dim=2, device="cpu", seed=0)
    assert wm.encode(torch.full((10,), float("nan"))) is None
    assert wm.encode(torch.full((2, 10), float("inf"))) is None
    assert wm.encode(torch.empty((0, 10))) is None
    assert wm.predict(torch.full((wm.latent_dim,), float("nan")), [0.0, 0.0]) is None
    assert wm.surprise(torch.full((10,), float("nan")), [0.0, 0.0], [0.0] * 10) is None


def test_code_world_probe_mode_without_initial_state_replaces_focus_marker() -> None:
    state = {
        "landmarks": [
            {"id": "a", "name": "auth", "purpose": "login", "rank": 10, "files": ["a.py"]}
        ],
        "chunks": [],
    }
    probe = CodeWorldAdapter(probe_mode=True)
    probe.observe(state)
    probe.step("focus_landmark_a")
    probe.step("focus_landmark_a")
    assert probe._last_env_state is not None
    lms = probe._last_env_state["landmarks"]
    assert len(lms) == 2
    assert sum(1 for lm in lms if lm.get("id") == "") == 1
