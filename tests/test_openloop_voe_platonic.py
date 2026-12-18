"""Tests for open-loop evaluation (F5), VoE counterfactuals (F6),
trajectory/VoE visualization CLI (F7), and clean-room Platonic SVD (F8).

Pure-numpy tests run unconditionally under ``.[dev]`` without torch.
Torch-backed tests use ``@needs_torch`` at collection time (no inline skips).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from contextlib import contextmanager

import numpy as np
import pytest
from awpredict import cli, eval_openloop, platonic_svd, viz, voe

_HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed")


# -- F5: TabularLookupBaseline & stratified bucketing (pure numpy) ------------


def test_tabular_lookup_exact_hit_miss_and_causal_rollout():
    g0 = [[5, 5, 5], [5, 14, 5], [5, 5, 5]]
    g1 = [[5, 14, 5], [5, 5, 5], [5, 5, 5]]
    g2 = [[5, 5, 14], [5, 5, 5], [5, 5, 5]]

    lkp = eval_openloop.TabularLookupBaseline()
    lkp.fit([(g0, "ACTION1", g1)])

    pred, hit = lkp.predict_step(g0, "ACTION1")
    assert hit is True
    assert pred == g1

    miss_pred, miss_hit = lkp.predict_step(g0, "ACTION4")
    assert miss_hit is False
    assert miss_pred == g0

    roll, hits = lkp.rollout(g0, ["ACTION1", "ACTION4", "ACTION2"])
    assert hits == 1
    assert roll == [g1, g1, g1]
    assert g2 != g1


def test_classify_window_mutually_exclusive_buckets():
    g_train = [[5, 5, 5, 5], [5, 14, 14, 5], [5, 5, 5, 5], [5, 5, 5, 5]]
    g_next = [[5, 14, 14, 5], [5, 5, 5, 5], [5, 5, 5, 5], [5, 5, 5, 5]]
    g_comp = [[5, 8, 5, 5], [5, 14, 14, 5], [5, 5, 5, 11], [5, 5, 5, 5]]

    lkp = eval_openloop.TabularLookupBaseline().fit([(g_train, "ACTION1", g_next)])
    comps = {eval_openloop.composition_signature(g_train)}

    assert (
        eval_openloop.classify_window([g_train, g_next], ["ACTION1"], lkp.seen_pairs, comps)
        == "seen_sa"
    )
    assert (
        eval_openloop.classify_window([g_train, g_next], ["ACTION2"], lkp.seen_pairs, comps)
        == "unseen_sa"
    )
    assert (
        eval_openloop.classify_window([g_comp, g_comp], ["ACTION1"], lkp.seen_pairs, comps)
        == "unseen_composition"
    )


# -- F6: Pure-numpy VoE summary metrics ---------------------------------------


def test_compute_voe_summary_spike_and_collapse():
    trace = []
    for t in range(6):
        trace.append(
            {
                "t": t,
                "surprise": 2.0,
                "frozen_surprise": 2.0,
                "cell_acc": 0.98,
                "frozen_cell_acc": 0.98,
                "lr": 0.001,
                "lr_factor": 1.0,
            }
        )
    for idx in range(20):
        t = 6 + idx
        surp = 20.0 if idx < 3 else max(2.5, 20.0 * (0.82 ** (idx - 2)))
        trace.append(
            {
                "t": t,
                "surprise": surp,
                "frozen_surprise": 19.5,
                "cell_acc": 0.70 if idx < 3 else 0.97,
                "frozen_cell_acc": 0.80,
                "lr": 0.004 if idx == 3 else 0.0015,
                "lr_factor": 4.0 if idx == 3 else 1.5,
            }
        )
    summary = voe.compute_voe_summary(trace, t_mut=6)
    assert summary["spike_ratio"] > 1.25
    assert summary["collapse_ratio"] < 0.75
    assert summary["spike_detected"] is True
    assert summary["collapsed"] is True
    assert summary["ttt_beats_frozen"] is True
    assert summary["peak_lr_factor"] == pytest.approx(4.0)


# -- F7: Offline trajectory visualization & CLI wiring ------------------------


def test_viz_trajectory_report_and_cli_input_with_voe_and_horizons(tmp_path):
    g0 = [[5, 5, 5, 5], [5, 14, 5, 5], [5, 5, 5, 5], [5, 5, 5, 5]]
    g1 = [[5, 14, 5, 5], [5, 5, 5, 5], [5, 5, 5, 5], [5, 5, 5, 5]]
    g2 = [[5, 14, 5, 5], [5, 5, 5, 5], [5, 5, 5, 5], [5, 5, 5, 5]]
    bundle = {
        "mode": "synthetic",
        "world": "test_grid4",
        "horizons": {
            "1": {
                "unseen_sa": {
                    "n_windows": 4,
                    "model": {"latent_mse": 0.01, "grid_cell_acc": 0.99},
                    "copy_last": {"latent_mse": 0.10, "grid_cell_acc": 0.85},
                    "tabular_lookup": {"latent_mse": 0.10, "grid_cell_acc": 0.85},
                    "beats_copy_last": True,
                    "beats_tabular_lookup": True,
                }
            }
        },
        "episodes": [
            {
                "episode_id": "ep0",
                "world": "test_grid4",
                "condition": "lewm_openloop",
                "seed": 0,
                "steps": [
                    {
                        "t": 0,
                        "obs": g0,
                        "action": "ACTION1",
                        "next_obs": g1,
                        "z_t": [0.0, 0.0, 0.1, 0.2],
                        "z_pred": [0.98, 0.02, 0.1, 0.2],
                        "z_dream": [0.98, 0.02, 0.1, 0.2],
                        "pred_obs": g1,
                        "dream_obs": g1,
                        "surprise": 0.05,
                        "lr": 0.001,
                        "mutation": False,
                    },
                    {
                        "t": 1,
                        "obs": g1,
                        "action": "ACTION1",
                        "next_obs": g2,
                        "z_t": [1.0, 0.0, 0.1, 0.2],
                        "z_pred": [1.05, 0.01, 0.1, 0.2],
                        "z_dream": [1.06, 0.02, 0.1, 0.2],
                        "pred_obs": g2,
                        "dream_obs": g2,
                        "surprise": 0.85,
                        "lr": 0.003,
                        "mutation": True,
                    },
                    {
                        "t": 2,
                        "obs": g2,
                        "action": "ACTION1",
                        "next_obs": g2,
                        "z_t": [1.05, 0.0, 0.1, 0.2],
                        "z_pred": [1.05, 0.0, 0.1, 0.2],
                        "z_dream": [1.05, 0.0, 0.1, 0.2],
                        "pred_obs": g2,
                        "dream_obs": g2,
                        "surprise": 0.12,
                        "lr": 0.0015,
                        "mutation": False,
                    },
                ],
                "metrics": {
                    "solved": True,
                    "actions_taken": 3,
                    "human_baseline": 3,
                    "rhae": 1.0,
                    "cloud_cost_usd": 0.0,
                },
            }
        ],
    }

    traj_json = tmp_path / "traj.json"
    traj_json.write_text(json.dumps(bundle), encoding="utf-8")
    loaded = viz.load_trajectories(traj_json)
    rep = viz.trajectory_report(loaded, horizons=(1,), voe=True)
    assert rep["ok"] is True
    assert rep["frames"] is not None
    assert rep["horizons"] is not None
    assert rep["voe_trace"] is not None

    page = viz.render_html(rep)
    assert 'id="filmstrip"' in page
    assert 'id="pca"' in page
    assert 'id="horizons"' in page
    assert 'id="voe"' in page
    assert "http://" not in page and "https://" not in page

    out_html = tmp_path / "out.html"
    rc = cli.main(
        ["viz", "--input", str(traj_json), "--voe", "--horizons", "1", "--out", str(out_html)]
    )
    assert rc == 0
    assert out_html.is_file()
    assert 'id="voe"' in out_html.read_text(encoding="utf-8")

    jsonl_path = tmp_path / "traj.jsonl"
    jsonl_path.write_text(json.dumps(bundle["episodes"][0]) + "\n", encoding="utf-8")
    assert cli.main(["viz", "--input", str(jsonl_path), "--out", str(tmp_path / "j.html")]) == 0

    assert cli.main(["viz", "--engine", "mlp"]) == 2
    assert cli.main(["viz", "--input", str(tmp_path / "missing.json")]) == 2


def test_new_modules_defer_torch_imports():
    script = (
        "import json, sys\n"
        "from awpredict import eval_openloop, platonic_svd, voe\n"
        "print(json.dumps({'torch': 'torch' in sys.modules}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip())["torch"] is False


# -- F8: Clean-room Platonic SVD Procrustes & ablation ------------------------


def test_platonic_procrustes_recovers_rotation_and_unequal_dims():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(160, 16))
    q_up, _ = np.linalg.qr(rng.normal(size=(24, 16)))
    y_up = (x @ q_up.T) * 2.5 + 0.35

    b_up = platonic_svd.fit_procrustes(x[:100], y_up[:100])
    assert b_up.orthonormal_err < 1e-6
    ev_up = platonic_svd.evaluate_bridge(b_up, x[100:], y_up[100:], seed=0)
    assert ev_up["top1"] == pytest.approx(1.0)
    assert ev_up["mean_cosine"] > 0.999
    assert ev_up["shuffled_top1"] < 0.1

    b_dn = platonic_svd.fit_procrustes(y_up[:100], x[:100])
    assert b_dn.orthonormal_err < 1e-6
    ev_dn = platonic_svd.evaluate_bridge(b_dn, y_up[100:], x[100:], seed=1)
    assert ev_dn["top1"] > 0.95

    x_big = rng.normal(size=(200, 12))
    q_eq, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    y_big = x_big @ q_eq
    b_eq = platonic_svd.fit_procrustes(x_big[:80], y_big[:80])
    ev_big = platonic_svd.evaluate_bridge(b_eq, x_big[80:], y_big[80:], seed=2)
    assert ev_big["top1"] == pytest.approx(1.0)
    assert ev_big["shuffled_top1"] < 0.05


def test_platonic_extract_pairs_respects_episode_boundaries():
    trajs = [
        {
            "episode_id": "ep_a",
            "steps": [
                {"t": 0, "z_t": [0.0, 0.0], "y_t": [0.0, 0.0, 0.0]},
                {"t": 1, "z_t": [1.0, 0.0], "y_t": [1.0, 0.0, 0.0]},
                {"t": 2, "z_t": [2.0, 0.0], "y_t": [2.0, 0.0, 0.0]},
            ],
        },
        {
            "episode_id": "ep_b",
            "steps": [
                {"t": 0, "z_t": [100.0, 50.0], "y_t": [10.0, 10.0, 10.0]},
                {"t": 1, "z_t": [101.0, 50.0], "y_t": [11.0, 10.0, 10.0]},
                {"t": 2, "z_t": [102.0, 50.0], "y_t": [12.0, 10.0, 10.0]},
            ],
        },
    ]
    pairs = platonic_svd.extract_trajectory_pairs(trajs, tau=1)
    assert pairs["x_tangent"].shape == (4, 2)
    assert np.allclose(pairs["x_tangent"], [[1.0, 0.0]] * 4)


def test_platonic_ablate_static_vs_tangent_episode_split():
    res = platonic_svd._synthetic_ablation_demo(seed=0, tau=1)
    assert res["split_mode"] == "episode"
    assert res["tangent"]["top1"] > res["static"]["top1"]
    assert res["delta"]["top1"] > 0.5
    assert res["chance_control_ok"] is True


def test_compute_voe_summary_empty_post_not_collapsed():
    empty_summary = voe.compute_voe_summary([], t_mut=5)
    assert empty_summary["spike_detected"] is False
    assert empty_summary["collapsed"] is False
    assert empty_summary["ttt_beats_frozen"] is False

    pre_only = [
        {
            "t": t,
            "surprise": 2.0,
            "frozen_surprise": 2.0,
            "cell_acc": 0.98,
            "frozen_cell_acc": 0.98,
            "lr": 0.001,
            "lr_factor": 1.0,
        }
        for t in range(4)
    ]
    pre_summary = voe.compute_voe_summary(pre_only, t_mut=5)
    assert pre_summary["k_adapt"] == 0
    assert pre_summary["spike_detected"] is False
    assert pre_summary["collapsed"] is False


def test_voe_snapshot_restores_game_emb():
    class _Mod:
        def __init__(self, val):
            self.w = [val]

        def state_dict(self):
            return {"w": list(self.w)}

        def load_state_dict(self, sd):
            self.w = list(sd["w"])

    class _FakeModel:
        def __init__(self):
            self.predictor = _Mod(1.0)
            self.decoder = _Mod(2.0)
            self.game_emb = _Mod(3.0)
            self._opt = _Mod(4.0)
            self._dec_opt = None
            self.lr = 0.001
            self.sig_lambda = 0.1

    class _FakeCtl:
        def __init__(self):
            self._mse_ema = 0.5
            self._steps = 10
            self.restored = False

        def restore(self):
            self.restored = True

    model = _FakeModel()
    ctl = _FakeCtl()
    snap = voe._snapshot_model(model, ctl)
    model.predictor.w[0] = 99.0
    model.game_emb.w[0] = 88.0
    ctl._steps = 999
    voe._restore_model(model, ctl, snap)
    assert model.predictor.w == [1.0]
    assert model.game_emb.w == [3.0]
    assert ctl._steps == 10
    assert ctl.restored is True


def test_viz_horizons_html_handles_none_n_windows():
    out = viz._horizons_html(
        {
            "unseen_sa": {
                "1": {
                    "n_windows": None,
                    "model": {"latent_mse": 0.01, "grid_cell_acc": 0.99},
                    "copy_last": {"latent_mse": 0.10, "grid_cell_acc": 0.85},
                    "tabular_lookup": {"latent_mse": 0.10, "grid_cell_acc": 0.85},
                    "beats_copy_last": True,
                    "beats_tabular_lookup": True,
                }
            }
        }
    )
    assert "<td>0</td>" in out
    assert "unseen_sa" in out


def test_platonic_svd_split_mode_random_fallback():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(20, 8))
    y = rng.normal(size=(20, 8))
    res_single = platonic_svd.ablate_static_vs_tangent(
        x, y, x, y, episode_ids=["only_ep"] * 20, seed=0
    )
    assert res_single["split_mode"] == "random_fallback"

    res_skew = platonic_svd.ablate_static_vs_tangent(
        x, y, x, y, episode_ids=["ep_big"] * 19 + ["ep_tiny"], holdout_frac=0.25, seed=0
    )
    assert res_skew["split_mode"] == "random_fallback"

    res_none = platonic_svd.ablate_static_vs_tangent(x, y, x, y, episode_ids=None, seed=0)
    assert res_none["split_mode"] == "random"


def test_platonic_svd_degenerate_constant_tie_breaking():
    const = np.ones((20, 8), dtype=np.float64)
    bridge_const = platonic_svd.fit_procrustes(const, const)
    ev_const = platonic_svd.evaluate_bridge(bridge_const, const, const, seed=0)
    assert ev_const["top1"] < 0.5
    assert ev_const["shuffled_top1"] < 0.5

    rank1 = np.outer(np.arange(1, 21, dtype=np.float64), np.ones(8, dtype=np.float64))
    bridge_r1 = platonic_svd.fit_procrustes(rank1, rank1)
    ev_r1 = platonic_svd.evaluate_bridge(bridge_r1, rank1, rank1, seed=0)
    assert ev_r1["top1"] < 0.5
    assert ev_r1["shuffled_top1"] < 0.5


# -- Torch-backed integration tests -------------------------------------------


@needs_torch
def test_voe_counterfactual_spike_and_ttt_collapse():
    res = voe.run_voe_counterfactual(
        seed=0,
        pretrain_steps=800,
        t_mut=8,
        k_adapt=48,
        eval_steps=12,
        device="auto",
    )
    m = res["voe_metrics"]
    assert m["spike_ratio"] > 1.25
    assert m["collapse_ratio"] < 0.75
    assert m["post_ttt_surprise"] < m["frozen_post_surprise"]
    assert m["post_ttt_cell_acc"] > m["frozen_post_cell_acc"]
    assert m["peak_lr_factor"] > 1.0


@needs_torch
def test_synthetic_openloop_beats_copy_last_and_lookup():
    res = eval_openloop.run_synthetic_openloop_eval(
        seed=0,
        train_steps=900,
        horizons=(1, 5, 10, 20),
        device="auto",
        n_eval_per_bucket=4,
    )
    for bucket in ("unseen_sa", "unseen_composition"):
        for h in ("1", "5", "10", "20"):
            row = res["strata"][bucket][h]
            assert row["beats_copy_last"] is True
            assert row["beats_tabular_lookup"] is True


@needs_torch
def test_platonic_ablation_on_lewm_trajectories():
    from awpredict.core import lewm

    @contextmanager
    def _env():
        saved = {k: os.environ.get(k) for k in ("ARC_WM_SPATIAL", "ARC_WM_DCH", "ARC_WM_BATCH")}
        os.environ.update({"ARC_WM_SPATIAL": "1", "ARC_WM_DCH": "8", "ARC_WM_BATCH": "16"})
        try:
            yield
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    with _env():
        model = lewm.LeWorldModel(grid=16, device="auto", seed=0)

    rng = np.random.default_rng(42)
    actions = ["ACTION1", "ACTION2", "ACTION3", "ACTION4"]
    deltas = {"ACTION1": (-1, 0), "ACTION2": (1, 0), "ACTION3": (0, -1), "ACTION4": (0, 1)}
    trajs = []
    for ep in range(16):
        y, x = int(rng.integers(2, 11)), int(rng.integers(2, 11))
        steps = []
        for t in range(12):
            g = np.full((16, 16), 5, dtype=int)
            g[y : y + 3, x : x + 3] = 14
            z = model.encode(g.tolist()).detach().cpu().numpy().tolist()
            a = actions[int(rng.integers(0, 4))]
            dy, dx = deltas[a]
            y = min(max(y + dy, 0), 13)
            x = min(max(x + dx, 0), 13)
            steps.append({"t": t, "obs": g.tolist(), "action": a, "z_t": z})
        trajs.append({"episode_id": f"lewm_ep_{ep}", "steps": steps})

    res = platonic_svd.run_platonic_ablation_on_trajectories(trajs, tau=1, seed=0)
    assert res["static"]["orthonormal_err"] < 1e-6
    assert res["tangent"]["orthonormal_err"] < 1e-6
    assert res["chance_control_ok"] is True
