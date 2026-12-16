"""Tests and Hard Oracle #3 for ``awpredict.core.slot_jepa.SlotJEPAWorldModel``.

Covers:
  * Lazy torch import contract (importing ``slot_jepa`` keeps ``sys.modules`` clean)
  * ``WorldModel`` protocol conformance, ``extract_grid_slots``, permutation
    equivariance, C-JEPA slot-mask gradient flow, atomic save/load
  * Hard Oracle 3A — Object Permanence Under Occlusion (4–6 steps behind an
    opaque central wall, ``< 5%`` normalized re-emergence position error and
    ``>= 4x`` better MSE than memoryless / copy-last baselines)
  * Hard Oracle 3B — Clutter & Distractor Invariance (trained on 0–1 distractor,
    evaluated with 0, 2, and 5 moving random distractors against a matched flat
    global-vector ``ContinuousJEPAWorldModel``; ``>= 85%`` success at 2 and 5
    distractors with near-zero degradation)
"""

from __future__ import annotations

import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Tuple

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from awpredict.contracts import WorldModel, conforms  # noqa: E402

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")


@pytest.fixture(autouse=True)
def _cpu_thread_cap():
    """Avoid OpenMP spin-wait overhead on tiny CPU tensors during tests."""
    prev = torch.get_num_threads()
    torch.set_num_threads(min(2, prev))
    try:
        yield
    finally:
        torch.set_num_threads(prev)


# =============================================================================
# Unit & Contract Tests
# =============================================================================


def test_lazy_torch_import() -> None:
    """Importing ``slot_jepa`` must not import ``torch`` or ``numpy``."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(PKG_ROOT)!r}); "
        "import awpredict.core.slot_jepa as m; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'numpy' not in sys.modules, 'numpy eagerly imported'; "
        "assert hasattr(m, 'SlotJEPAWorldModel') and hasattr(m, 'extract_grid_slots')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_world_model_protocol_conformance() -> None:
    from awpredict.core.slot_jepa import SlotJEPAWorldModel

    m = SlotJEPAWorldModel(slot_obs_dim=5, action_dim=2, slot_dim=16, hidden_dim=32, device="cpu", seed=1)
    assert m.ok is True
    assert conforms(m, WorldModel) == []
    assert isinstance(m, WorldModel)
    assert hasattr(m, "lr") and hasattr(m, "sig_lambda") and m._opt is not None


def test_extract_grid_slots() -> None:
    from awpredict.core.slot_jepa import SlotJEPAWorldModel, extract_grid_slots

    grid = [[0] * 10 for _ in range(10)]
    # Object 1 (color 2): 2x2 square at top-left
    grid[1][1] = grid[1][2] = grid[2][1] = grid[2][2] = 2
    # Object 2 (color 5): 1x3 bar at bottom-right
    grid[8][6] = grid[8][7] = grid[8][8] = 5

    slots, vis = extract_grid_slots(grid, max_slots=4)
    assert len(slots) == 4 and len(slots[0]) == 6
    assert vis == [1.0, 1.0, 0.0, 0.0]
    # First object (color 2) centroid around (2.0/10, 2.0/10)
    assert abs(slots[0][0] - 0.2) < 1e-6 and abs(slots[0][1] - 0.2) < 1e-6
    assert abs(slots[0][5] - 0.2) < 1e-6
    # Second object (color 5)
    assert abs(slots[1][0] - 0.75) < 1e-6 and abs(slots[1][1] - 0.85) < 1e-6

    # Empty grid returns all zeros and zero visibility
    empty_slots, empty_vis = extract_grid_slots([[0] * 6 for _ in range(6)], max_slots=3)
    assert empty_vis == [0.0, 0.0, 0.0]
    assert all(all(v == 0.0 for v in row) for row in empty_slots)

    # Auto-extraction inside SlotJEPAWorldModel.encode
    m = SlotJEPAWorldModel(slot_obs_dim=6, action_dim=2, slot_dim=16, max_slots=4, device="cpu", seed=2)
    z = m.encode(grid)
    assert z is not None and tuple(z.shape) == (4, 16)


def test_permutation_equivariance() -> None:
    from awpredict.core.slot_jepa import SlotJEPAWorldModel

    m = SlotJEPAWorldModel(slot_obs_dim=5, action_dim=2, slot_dim=24, hidden_dim=48, device="cpu", seed=3)
    obs = [
        [0.10, 0.20, 0.01, -0.02, 0.0],
        [0.45, 0.55, 0.05, 0.01, 1.0],
        [0.80, 0.30, -0.04, 0.03, -1.0],
        [0.25, 0.75, 0.02, -0.05, -1.0],
    ]
    perm = [2, 0, 3, 1]
    obs_perm = [obs[i] for i in perm]
    act = [0.4, -0.6]

    z = m.encode(obs)
    z_perm = m.encode(obs_perm)
    assert torch.allclose(z_perm, z[perm], atol=1e-5)

    z_next = m.predict(z, act)
    z_perm_next = m.predict(z_perm, act)
    assert torch.allclose(z_perm_next, z_next[perm], atol=1e-5)


def test_cjepa_masking_updates_token_and_preserves_anchor() -> None:
    from awpredict.core.slot_jepa import SlotJEPAWorldModel

    m = SlotJEPAWorldModel(
        slot_obs_dim=5,
        action_dim=2,
        slot_dim=16,
        hidden_dim=32,
        object_mask_prob=0.5,
        rollout_steps=0,
        device="cpu",
        seed=4,
    )
    rng = random.Random(4)
    for _ in range(30):
        s0 = [[rng.random() for _ in range(5)] for _ in range(3)]
        a = [rng.uniform(-1, 1), rng.uniform(-1, 1)]
        s1 = [[v + 0.02 for v in row] for row in s0]
        assert m.observe(s0, a, s1)

    z_anchor = m.encode([[0.2] * 5, [0.5] * 5, [0.8] * 5]).unsqueeze(0)
    z_before = z_anchor.clone()
    z_masked, mask_bool = m._apply_cjepa_slot_mask(z_anchor, torch.ones(1, 3))
    assert torch.equal(z_anchor, z_before), "identity anchor violated: z0 was mutated"
    assert int(mask_bool.sum().item()) in (1, 2)
    assert not torch.equal(z_masked, z_anchor)

    tok0 = m.predictor.slot_mask_token.detach().clone()
    out = m.train_step(batch_size=16, steps=5)
    assert out is not None and out["mask_mse"] >= 0.0
    moved = float((m.predictor.slot_mask_token.detach() - tok0).abs().max().item())
    assert moved > 0.0, "C-JEPA slot_mask_token did not receive gradient"


def test_save_load_roundtrip_and_missing_file(tmp_path: Path) -> None:
    from awpredict.core.slot_jepa import SlotJEPAWorldModel

    m1 = SlotJEPAWorldModel(slot_obs_dim=5, action_dim=2, slot_dim=16, hidden_dim=32, device="cpu", seed=5)
    assert m1.load(str(tmp_path / "does_not_exist.pt")) is False

    rng = random.Random(5)
    for _ in range(20):
        s0 = [[rng.random() for _ in range(5)] for _ in range(2)]
        a = [rng.uniform(-1, 1), rng.uniform(-1, 1)]
        s1 = [[v + 0.01 for v in row] for row in s0]
        m1.observe(s0, a, s1)
    m1.train_step(batch_size=10, steps=4)

    ckpt = str(tmp_path / "slot_jepa.pt")
    assert m1.save(ckpt) is True

    m2 = SlotJEPAWorldModel(slot_obs_dim=5, action_dim=2, slot_dim=16, hidden_dim=32, device="cpu", seed=99)
    assert m2.load(ckpt) is True
    assert m2.step == m1.step

    obs0 = [[0.2, 0.3, 0.05, 0.01, 0.0], [0.4, 0.6, -0.05, 0.02, 1.0]]
    obs1 = [[0.25, 0.31, 0.05, 0.01, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]]
    act = [0.3, -0.2]

    z1 = m1.encode(obs0)
    z2 = m2.encode(obs0)
    assert torch.allclose(z1, z2, atol=1e-5)
    assert torch.allclose(m1.predict(z1, act), m2.predict(z2, act), atol=1e-5)

    b1 = m1.filter_step(z1, act, obs1, visible=[1.0, 0.0])
    b2 = m2.filter_step(z2, act, obs1, visible=[1.0, 0.0])
    assert torch.allclose(b1, b2, atol=1e-5)
    # Strictly carries prior prediction on occluded slot 1
    assert torch.allclose(b1[1], m1.predict(z1, act)[1], atol=1e-6)


# =============================================================================
# Hard Oracle 3A — Object Permanence Under Occlusion
# =============================================================================


class _OcclusionBoxEnv:
    """2D physics box [0, 1]^2 with an agent, a moving ball, and an opaque wall x in [0.35, 0.65]."""

    OCCLUDER_MIN = 0.35
    OCCLUDER_MAX = 0.65

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.ax = 0.2
        self.ay = 0.2
        self.avx = 0.0
        self.avy = 0.0
        self.bx = 0.15
        self.by = 0.5
        self.bvx = 0.06
        self.bvy = 0.01

    def reset(self, crossing_test: bool = False) -> Tuple[List[List[float]], List[float]]:
        self.ax = self.rng.uniform(0.10, 0.90)
        self.ay = self.rng.uniform(0.10, 0.90)
        self.avx = self.rng.uniform(-0.03, 0.03)
        self.avy = self.rng.uniform(-0.03, 0.03)

        if crossing_test:
            go_right = self.rng.random() < 0.5
            speed_x = self.rng.uniform(0.054, 0.068)  # 0.30 / speed_x -> 4..6 occluded steps
            if go_right:
                self.bx = self.rng.uniform(0.14, 0.24)
                self.bvx = speed_x
            else:
                self.bx = self.rng.uniform(0.76, 0.86)
                self.bvx = -speed_x
            self.by = self.rng.uniform(0.22, 0.78)
            self.bvy = self.rng.uniform(-0.025, 0.025)
        else:
            self.bx = self.rng.uniform(0.08, 0.92)
            self.by = self.rng.uniform(0.08, 0.92)
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            self.bvx = sign * self.rng.uniform(0.045, 0.075)
            self.bvy = self.rng.uniform(-0.03, 0.03)

        return self.observe(apply_occluder=crossing_test)

    def _raw_slots(self) -> List[List[float]]:
        return [
            [self.ax, self.ay, self.avx, self.avy, 0.0],
            [self.bx, self.by, self.bvx, self.bvy, 1.0],
        ]

    def is_ball_occluded(self) -> bool:
        return self.OCCLUDER_MIN <= self.bx <= self.OCCLUDER_MAX

    def observe(self, apply_occluder: bool = True) -> Tuple[List[List[float]], List[float]]:
        slots = self._raw_slots()
        vis = [1.0, 1.0]
        if apply_occluder and self.is_ball_occluded():
            slots[1] = [0.0, 0.0, 0.0, 0.0, 0.0]
            vis[1] = 0.0
        return slots, vis

    def step(
        self,
        action: List[float],
        apply_occluder: bool = True,
    ) -> Tuple[List[List[float]], List[float], List[List[float]]]:
        act_x = max(-1.0, min(1.0, float(action[0])))
        act_y = max(-1.0, min(1.0, float(action[1])))

        self.avx = 0.6 * self.avx + 0.04 * act_x
        self.avy = 0.6 * self.avy + 0.04 * act_y
        self.ax = max(0.05, min(0.95, self.ax + self.avx))
        self.ay = max(0.05, min(0.95, self.ay + self.avy))

        self.bx += self.bvx
        self.by += self.bvy
        if self.bx < 0.05:
            self.bx = 0.10 - self.bx
            self.bvx = abs(self.bvx)
        elif self.bx > 0.95:
            self.bx = 1.90 - self.bx
            self.bvx = -abs(self.bvx)
        if self.by < 0.05:
            self.by = 0.10 - self.by
            self.bvy = abs(self.bvy)
        elif self.by > 0.95:
            self.by = 1.90 - self.by
            self.bvy = -abs(self.bvy)

        raw = self._raw_slots()
        obs, vis = self.observe(apply_occluder=apply_occluder)
        return obs, vis, raw


def _fit_ridge_pos_probe(z_train: np.ndarray, pos_train: np.ndarray, reg: float = 1e-3) -> np.ndarray:
    """Closed-form linear ridge probe mapping frozen JEPA slot latents -> (x, y)."""
    ones = np.ones((z_train.shape[0], 1), dtype=np.float64)
    X = np.concatenate([z_train.astype(np.float64), ones], axis=1)
    D = X.shape[1]
    A = X.T @ X + reg * np.eye(D)
    A[-1, -1] -= reg
    W = np.linalg.solve(A, X.T @ pos_train.astype(np.float64))
    return W


def _apply_probe(weights: np.ndarray, z: np.ndarray) -> np.ndarray:
    z_arr = np.atleast_2d(z.astype(np.float64))
    ones = np.ones((z_arr.shape[0], 1), dtype=np.float64)
    return np.concatenate([z_arr, ones], axis=1) @ weights


def _fit_frozen_pos_probe(z_train: Any, pos_train: np.ndarray) -> Any:
    """Train a tiny 2-layer readout probe on FROZEN JEPA latents (zero grad to world model)."""
    import torch.nn as nn

    torch.manual_seed(0)
    z_t = z_train.detach().float()
    y_t = torch.tensor(pos_train, dtype=torch.float32)
    probe = nn.Sequential(nn.Linear(z_t.shape[-1], 32), nn.GELU(), nn.Linear(32, 2))
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2)
    for _ in range(200):
        loss = ((probe(z_t) - y_t) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    probe.eval()
    return probe


def test_oracle_3a_object_permanence_under_occlusion() -> None:
    """Hard Oracle 3A: 4–6 step occlusion behind opaque wall x in [0.35, 0.65]."""
    from awpredict.core.slot_jepa import SlotJEPAWorldModel

    model = SlotJEPAWorldModel(
        slot_obs_dim=5,
        action_dim=2,
        slot_dim=16,
        hidden_dim=64,
        num_heads=4,
        sig_lambda=0.04,
        sig_m=24,
        sig_t=8,
        object_mask_prob=0.3,
        rollout_steps=6,
        rollout_weight=2.5,
        sparsity_lambda=2e-3,
        lr=3e-3,
        batch_size=64,
        device="cpu",
        seed=42,
    )

    env = _OcclusionBoxEnv(seed=100)
    rng = random.Random(101)
    ball_probe_slots: List[List[float]] = []
    ball_probe_pos: List[List[float]] = []

    # Collect 75 unoccluded training episodes (length 14) so JEPA learns clean physics
    for _ in range(75):
        obs0, vis0 = env.reset(crossing_test=False)
        obs_seq = [obs0]
        vis_seq = [vis0]
        act_seq = []
        ball_probe_slots.append(obs0[1])
        ball_probe_pos.append([obs0[1][0], obs0[1][1]])
        for _ in range(14):
            a = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]
            nxt, nvis, raw = env.step(a, apply_occluder=False)
            act_seq.append(a)
            obs_seq.append(nxt)
            vis_seq.append(nvis)
            ball_probe_slots.append(raw[1])
            ball_probe_pos.append([raw[1][0], raw[1][1]])
        model.observe_episode(obs_seq, act_seq, visible_seq=vis_seq)

    # Train SlotJEPAWorldModel (pure JEPA + C-JEPA slot masking + multi-step occluded rollout)
    model.train_step(batch_size=64, steps=220)
    for pg in model._opt.param_groups:
        pg["lr"] = 6e-4
    metrics = model.train_step(batch_size=64, steps=140)
    assert metrics is not None and math.isfinite(metrics["loss"])

    # Fit external readout probes on FROZEN JEPA slot latents (zero gradient to world model)
    probe_tensor = torch.tensor(ball_probe_slots, dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        model.encoder.eval()
        z_probe_t = model.encoder(probe_tensor).squeeze(1)
    pos_arr = np.array(ball_probe_pos, dtype=np.float64)
    W_lin = _fit_ridge_pos_probe(z_probe_t.cpu().numpy(), pos_arr, reg=10.0)
    mlp_probe = _fit_frozen_pos_probe(z_probe_t, pos_arr)

    # Evaluate on 20 held-out occlusion crossing episodes (4–6 occluded steps)
    test_env = _OcclusionBoxEnv(seed=777)
    eval_rng = random.Random(778)

    model_lat_mses: List[float] = []
    copy_lat_mses: List[float] = []
    memless_lat_mses: List[float] = []
    model_pos_errs: List[float] = []
    lin_pos_errs: List[float] = []
    model_pos_mses: List[float] = []
    copy_pos_mses: List[float] = []
    occl_lengths: List[int] = []

    n_eval = 20
    attempts = 0
    while len(occl_lengths) < n_eval and attempts < 60:
        attempts += 1
        obs0, vis0 = test_env.reset(crossing_test=True)
        obs_seq = [obs0]
        vis_seq = [vis0]
        raw_seq = [test_env._raw_slots()]
        act_seq = []

        for _ in range(14):
            a = [eval_rng.uniform(-1.0, 1.0), eval_rng.uniform(-1.0, 1.0)]
            o, v, r = test_env.step(a, apply_occluder=True)
            act_seq.append(a)
            obs_seq.append(o)
            vis_seq.append(v)
            raw_seq.append(r)

        # Find contiguous occlusion span [t_enter .. t_re - 1]
        occl_idx = [t for t, v in enumerate(vis_seq) if v[1] < 0.5]
        if not occl_idx:
            continue
        t_enter = occl_idx[0]
        t_re = occl_idx[-1] + 1
        span = t_re - t_enter
        if not (4 <= span <= 6) or t_enter < 1 or t_re >= len(obs_seq):
            continue
        if any(vis_seq[t][1] > 0.5 for t in range(t_enter, t_re)):
            continue
        if vis_seq[t_re][1] < 0.5:
            continue

        occl_lengths.append(span)

        # Run occlusion-aware belief filter
        _, priors = model.predict_with_memory(
            obs_seq, act_seq, visible_seq=vis_seq, return_priors=True
        )
        z_pred_re = priors[t_re][1]  # Predicted ball latent BEFORE seeing re-emergence
        z_true_re = model.encode(raw_seq[t_re])[1]
        z_last_vis = model.encode(obs_seq[t_enter - 1])[1]
        # Memoryless baseline: encodes zeroed occluded obs at t_re - 1 and predicts one step
        z_occl_memless = model.predict(model.encode(obs_seq[t_re - 1]), act_seq[t_re - 1])[1]

        model_lat_mses.append(float(((z_pred_re - z_true_re) ** 2).mean().item()))
        copy_lat_mses.append(float(((z_last_vis - z_true_re) ** 2).mean().item()))
        memless_lat_mses.append(float(((z_occl_memless - z_true_re) ** 2).mean().item()))

        with torch.no_grad():
            pos_pred = mlp_probe(z_pred_re.unsqueeze(0))[0].cpu().numpy()
        pos_lin = _apply_probe(W_lin, z_pred_re.cpu().numpy())[0]
        pos_true = np.array([raw_seq[t_re][1][0], raw_seq[t_re][1][1]], dtype=np.float64)
        pos_last = np.array([obs_seq[t_enter - 1][1][0], obs_seq[t_enter - 1][1][1]], dtype=np.float64)

        model_pos_errs.append(float(np.linalg.norm(pos_pred - pos_true)))
        lin_pos_errs.append(float(np.linalg.norm(pos_lin - pos_true)))
        model_pos_mses.append(float(np.mean((pos_pred - pos_true) ** 2)))
        copy_pos_mses.append(float(np.mean((pos_last - pos_true) ** 2)))

    assert len(occl_lengths) == n_eval, f"only found {len(occl_lengths)} valid crossing episodes"
    mean_pos_err = float(np.mean(model_pos_errs))
    mean_lin_err = float(np.mean(lin_pos_errs))
    mean_model_lat_mse = float(np.mean(model_lat_mses))
    mean_copy_lat_mse = float(np.mean(copy_lat_mses))
    mean_memless_lat_mse = float(np.mean(memless_lat_mses))
    mean_model_pos_mse = float(np.mean(model_pos_mses))
    mean_copy_pos_mse = float(np.mean(copy_pos_mses))

    lat_ratio_copy = mean_copy_lat_mse / max(mean_model_lat_mse, 1e-9)
    lat_ratio_memless = mean_memless_lat_mse / max(mean_model_lat_mse, 1e-9)
    pos_ratio_copy = mean_copy_pos_mse / max(mean_model_pos_mse, 1e-9)

    print(
        f"\n[Oracle 3A Occlusion Permanence] episodes={n_eval} "
        f"occl_steps={min(occl_lengths)}-{max(occl_lengths)} "
        f"pos_err={mean_pos_err * 100:.2f}% (linear_probe={mean_lin_err * 100:.2f}%) "
        f"lat_mse={mean_model_lat_mse:.5f} "
        f"copy_lat_mse={mean_copy_lat_mse:.5f} ({lat_ratio_copy:.1f}x) "
        f"memless_lat_mse={mean_memless_lat_mse:.5f} ({lat_ratio_memless:.1f}x) "
        f"pos_mse_ratio={pos_ratio_copy:.1f}x"
    )

    assert mean_pos_err < 0.05, f"Re-emergence position error {mean_pos_err:.4f} >= 5%"
    assert lat_ratio_copy >= 4.0, f"Latent MSE ratio vs copy-last {lat_ratio_copy:.2f}x < 4x"
    assert lat_ratio_memless >= 4.0, f"Latent MSE ratio vs memoryless {lat_ratio_memless:.2f}x < 4x"
    assert pos_ratio_copy >= 4.0, f"Position MSE ratio vs copy-last {pos_ratio_copy:.2f}x < 4x"


# =============================================================================
# Hard Oracle 3B — Clutter & Distractor Invariance
# =============================================================================


class _PushBlockClutterEnv:
    """2D Push-Block arena with variable moving random distractor blocks.

    Slots (dim=5: ``[x, y, vx, vy, role_id]``):
      * slot 0 (``role_id=0.0``): agent controlled by 2D action ``[-1, 1]^2``
      * slot 1 (``role_id=1.0``): target block pushed when agent enters contact radius
      * slots 2..1+K (``role_id=-1.0``): autonomous bouncing distractor blocks
    """

    STEP_SCALE = 0.08
    PUSH_RADIUS = 0.18
    MAX_SLOTS = 7

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.n_distractors = 0
        self.agent = [0.5, 0.5, 0.0, 0.0]
        self.block = [0.5, 0.5, 0.0, 0.0]
        self.distractors: List[List[float]] = []
        self.goal_pos = [0.5, 0.5]
        self.slot_order: List[int] = [0, 1]

    def reset(
        self,
        n_distractors: int = 0,
        eval_task: bool = False,
        shuffle_slots: bool = False,
    ) -> Tuple[List[List[float]], List[List[float]]]:
        self.n_distractors = int(n_distractors)

        if eval_task:
            # Place target block in central region and goal 0.22-0.34 away
            bx = self.rng.uniform(0.32, 0.68)
            by = self.rng.uniform(0.32, 0.68)
            theta = self.rng.uniform(0.0, 2.0 * math.pi)
            dist = self.rng.uniform(0.22, 0.30)
            gx = max(0.14, min(0.86, bx + dist * math.cos(theta)))
            gy = max(0.14, min(0.86, by + dist * math.sin(theta)))
            # Place agent roughly behind block along push line (must align & push)
            push_ang = math.atan2(gy - by, gx - bx)
            a_ang = push_ang + math.pi + self.rng.uniform(-0.45, 0.45)
            a_dist = self.rng.uniform(0.14, 0.21)
            ax = max(0.08, min(0.92, bx + a_dist * math.cos(a_ang)))
            ay = max(0.08, min(0.92, by + a_dist * math.sin(a_ang)))
            self.agent = [ax, ay, 0.0, 0.0]
            self.block = [bx, by, 0.0, 0.0]
            self.goal_pos = [gx, gy]
        else:
            bx = self.rng.uniform(0.18, 0.82)
            by = self.rng.uniform(0.18, 0.82)
            if self.rng.random() < 0.75:
                # Focus 75% of training resets near the block so contact physics is richly covered
                ang = self.rng.uniform(0.0, 2.0 * math.pi)
                r = self.rng.uniform(0.10, 0.26)
                ax = max(0.06, min(0.94, bx + r * math.cos(ang)))
                ay = max(0.06, min(0.94, by + r * math.sin(ang)))
            else:
                ax = self.rng.uniform(0.08, 0.92)
                ay = self.rng.uniform(0.08, 0.92)
            self.agent = [ax, ay, 0.0, 0.0]
            self.block = [bx, by, 0.0, 0.0]
            self.goal_pos = [self.rng.uniform(0.2, 0.8), self.rng.uniform(0.2, 0.8)]

        self.distractors = []
        for _ in range(self.n_distractors):
            dx = self.rng.uniform(0.10, 0.90)
            dy = self.rng.uniform(0.10, 0.90)
            dvx = self.rng.uniform(-0.07, 0.07)
            dvy = self.rng.uniform(-0.07, 0.07)
            if abs(dvx) + abs(dvy) < 0.04:
                dvx = 0.05 if dvx >= 0 else -0.05
            self.distractors.append([dx, dy, dvx, dvy])

        self.slot_order = list(range(2 + self.n_distractors))
        if shuffle_slots and len(self.slot_order) > 2:
            self.rng.shuffle(self.slot_order)

        return self.observe(), self.goal_obs()

    def observe(self) -> List[List[float]]:
        slots = [
            [self.agent[0], self.agent[1], self.agent[2], self.agent[3], 0.0],
            [self.block[0], self.block[1], self.block[2], self.block[3], 1.0],
        ]
        for d in self.distractors:
            slots.append([d[0], d[1], d[2], d[3], -1.0])
        return [slots[i] for i in self.slot_order]

    def goal_obs(self) -> List[List[float]]:
        """Goal observation: target block at goal_pos, agent behind it, distractors arbitrary."""
        gx, gy = self.goal_pos
        dx = gx - self.block[0]
        dy = gy - self.block[1]
        dnorm = max(1e-5, math.hypot(dx, dy))
        agx = max(0.06, min(0.94, gx - 0.16 * (dx / dnorm)))
        agy = max(0.06, min(0.94, gy - 0.16 * (dy / dnorm)))
        slots = [
            [agx, agy, 0.0, 0.0, 0.0],
            [gx, gy, 0.0, 0.0, 1.0],
        ]
        # Distractors in goal snapshot sit at unrelated positions
        for d in self.distractors:
            slots.append([1.0 - d[0], 1.0 - d[1], 0.0, 0.0, -1.0])
        return [slots[i] for i in self.slot_order]

    def step(self, action: List[float]) -> List[List[float]]:
        ax = max(-1.0, min(1.0, float(action[0]))) * self.STEP_SCALE
        ay = max(-1.0, min(1.0, float(action[1]))) * self.STEP_SCALE

        new_ax = max(0.05, min(0.95, self.agent[0] + ax))
        new_ay = max(0.05, min(0.95, self.agent[1] + ay))
        dvx_a = new_ax - self.agent[0]
        dvy_a = new_ay - self.agent[1]
        self.agent = [new_ax, new_ay, dvx_a, dvy_a]

        # Smooth contact push: when agent is within PUSH_RADIUS of target block
        dx = self.block[0] - new_ax
        dy = self.block[1] - new_ay
        dist = math.hypot(dx, dy)
        old_bx, old_by = self.block[0], self.block[1]
        if dist < self.PUSH_RADIUS:
            if dist < 1e-5:
                ux, uy = (1.0, 0.0) if abs(dvx_a) + abs(dvy_a) < 1e-5 else (
                    dvx_a / math.hypot(dvx_a, dvy_a),
                    dvy_a / math.hypot(dvx_a, dvy_a),
                )
            else:
                ux, uy = dx / dist, dy / dist
            overlap = self.PUSH_RADIUS - dist
            # Push block along separation vector + agent velocity component
            push_x = ux * overlap * 0.85 + dvx_a * 0.45
            push_y = uy * overlap * 0.85 + dvy_a * 0.45
            new_bx = max(0.05, min(0.95, old_bx + push_x))
            new_by = max(0.05, min(0.95, old_by + push_y))
            self.block = [new_bx, new_by, new_bx - old_bx, new_by - old_by]
        else:
            self.block = [old_bx, old_by, 0.0, 0.0]

        # Autonomous bouncing distractors (independent of agent actions)
        for d in self.distractors:
            nx = d[0] + d[2]
            ny = d[1] + d[3]
            if nx < 0.05:
                nx = 0.10 - nx
                d[2] = abs(d[2])
            elif nx > 0.95:
                nx = 1.90 - nx
                d[2] = -abs(d[2])
            if ny < 0.05:
                ny = 0.10 - ny
                d[3] = abs(d[3])
            elif ny > 0.95:
                ny = 1.90 - ny
                d[3] = -abs(d[3])
            d[0], d[1] = nx, ny

        return self.observe()

    def block_goal_dist(self) -> float:
        return math.hypot(self.block[0] - self.goal_pos[0], self.block[1] - self.goal_pos[1])


def _flatten_slots(slots: List[List[float]], max_slots: int = 7) -> List[float]:
    """Zero-pad or truncate slot matrix into a fixed flat vector for ContinuousJEPAWorldModel."""
    out: List[float] = []
    for i in range(max_slots):
        if i < len(slots):
            out.extend(slots[i])
        else:
            out.extend([0.0, 0.0, 0.0, 0.0, 0.0])
    return out


def test_oracle_3b_clutter_distractor_invariance() -> None:
    """Hard Oracle 3B: trained on 0–1 distractor, evaluated with 0, 2, and 5 distractors."""
    from awpredict.core.continuous_jepa import ContinuousJEPAWorldModel
    from awpredict.core.slot_jepa import SlotJEPAWorldModel

    max_slots = _PushBlockClutterEnv.MAX_SLOTS
    slot_obs_dim = 5
    action_dim = 2

    slot_wm = SlotJEPAWorldModel(
        slot_obs_dim=slot_obs_dim,
        action_dim=action_dim,
        slot_dim=16,
        hidden_dim=64,
        num_heads=4,
        sig_lambda=0.05,
        sig_m=24,
        sig_t=8,
        object_mask_prob=0.25,
        rollout_steps=3,
        rollout_weight=0.5,
        sparsity_lambda=5e-3,
        lr=3e-3,
        batch_size=64,
        cem_horizon=6,
        cem_iters=5,
        cem_samples=64,
        cem_elites=10,
        device="cpu",
        seed=17,
    )

    flat_wm = ContinuousJEPAWorldModel(
        obs_dim=max_slots * slot_obs_dim,
        action_dim=action_dim,
        latent_dim=48,
        hidden_dim=96,
        sig_lambda=0.1,
        lr=3e-3,
        batch_size=64,
        cem_horizon=6,
        cem_iters=5,
        cem_samples=64,
        cem_elites=10,
        device="cpu",
        seed=17,
    )

    # Generate identical training data with ONLY 0 or 1 distractor
    train_env = _PushBlockClutterEnv(seed=200)
    rng = random.Random(201)
    for ep in range(100):
        n_dist = 0 if ep % 3 != 0 else 1
        obs, _ = train_env.reset(n_distractors=n_dist, eval_task=False, shuffle_slots=False)
        for step_idx in range(12):
            # Mix directed pushing toward/through the block with random exploration
            if step_idx % 3 == 0:
                dx = train_env.block[0] - train_env.agent[0] + rng.uniform(-0.1, 0.1)
                dy = train_env.block[1] - train_env.agent[1] + rng.uniform(-0.1, 0.1)
                norm = max(1e-5, math.hypot(dx, dy))
                act = [
                    max(-1.0, min(1.0, dx / norm + rng.uniform(-0.3, 0.3))),
                    max(-1.0, min(1.0, dy / norm + rng.uniform(-0.3, 0.3))),
                ]
            else:
                act = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]
            nxt = train_env.step(act)
            done = step_idx == 11
            slot_wm.observe(obs, act, nxt, done=done)
            flat_wm.observe(
                _flatten_slots(obs, max_slots),
                act,
                _flatten_slots(nxt, max_slots),
            )
            obs = nxt

    # Train both models with matched optimization steps
    slot_metrics = slot_wm.train_step(batch_size=64, steps=220)
    flat_metrics = flat_wm.train_step(batch_size=64, steps=220)
    assert slot_metrics is not None and flat_metrics is not None

    # Evaluate closed-loop MPC goal-reaching with 0, 2, and 5 moving distractors
    # (unordered slot detection: distractors interleave with agent/target slots)
    n_eval_episodes = 20
    max_mpc_steps = 14
    success_tol = 0.12

    slot_success: dict[int, float] = {}
    flat_success: dict[int, float] = {}

    for n_dist in (0, 2, 5):
        s_wins = 0
        f_wins = 0
        for ep in range(n_eval_episodes):
            ep_seed = 5000 + n_dist * 100 + ep

            # 1) SlotJEPAWorldModel (auto-infers controllable target slots, target_slots=None!)
            env_s = _PushBlockClutterEnv(seed=ep_seed)
            obs_s, goal_s = env_s.reset(
                n_distractors=n_dist, eval_task=True, shuffle_slots=(n_dist > 0)
            )
            for _ in range(max_mpc_steps):
                if env_s.block_goal_dist() <= success_tol:
                    break
                plan_s = slot_wm.plan(obs_s, goal_s, target_slots=None)
                obs_s = env_s.step(plan_s[0])
            if env_s.block_goal_dist() <= success_tol:
                s_wins += 1

            # 2) Flat global-vector ContinuousJEPAWorldModel on the exact same episode
            env_f = _PushBlockClutterEnv(seed=ep_seed)
            obs_f, goal_f = env_f.reset(
                n_distractors=n_dist, eval_task=True, shuffle_slots=(n_dist > 0)
            )
            goal_f_flat = _flatten_slots(goal_f, max_slots)
            for _ in range(max_mpc_steps):
                if env_f.block_goal_dist() <= success_tol:
                    break
                plan_f = flat_wm.plan(_flatten_slots(obs_f, max_slots), goal_f_flat)
                obs_f = env_f.step(plan_f[0])
            if env_f.block_goal_dist() <= success_tol:
                f_wins += 1

        slot_success[n_dist] = s_wins / float(n_eval_episodes)
        flat_success[n_dist] = f_wins / float(n_eval_episodes)

    degradation = slot_success[0] - slot_success[5]
    print(
        f"\n[Oracle 3B Clutter Invariance] "
        f"SlotJEPA: 0d={slot_success[0] * 100:.1f}%, 2d={slot_success[2] * 100:.1f}%, "
        f"5d={slot_success[5] * 100:.1f}% (drop 0->5: {degradation * 100:+.1f}pp) | "
        f"FlatContinuousJEPA: 0d={flat_success[0] * 100:.1f}%, "
        f"2d={flat_success[2] * 100:.1f}%, 5d={flat_success[5] * 100:.1f}%"
    )

    assert slot_success[0] >= 0.85, f"SlotJEPA 0-distractor success {slot_success[0]:.2f} < 0.85"
    assert slot_success[2] >= 0.85, f"SlotJEPA 2-distractor success {slot_success[2]:.2f} < 0.85"
    assert slot_success[5] >= 0.85, f"SlotJEPA 5-distractor success {slot_success[5]:.2f} < 0.85"
    assert abs(degradation) <= 0.15, f"Excessive degradation 0->5 distractors: {degradation:.2f}"
    assert slot_success[2] > flat_success[2] + 0.25, (
        f"SlotJEPA ({slot_success[2]:.2f}) did not decisively beat flat baseline ({flat_success[2]:.2f}) at 2d"
    )
    assert slot_success[5] > flat_success[5] + 0.35, (
        f"SlotJEPA ({slot_success[5]:.2f}) did not decisively beat flat baseline ({flat_success[5]:.2f}) at 5d"
    )
