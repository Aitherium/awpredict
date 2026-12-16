"""Hard Oracle #1 for Hierarchical Long-Horizon JEPA (H-JEPA).

Verifies:
  1. WorldModel protocol conformance, degraded-input safety, continuous-action support,
     and exact save/load roundtrip (atol=1e-5).
  2. Epps-Pulley SIGReg prevents representation collapse (z.std() > 0.3) and SimVQ
     maintains a diverse macro-option codebook.
  3. Level-1 macro predictor P1 beats copy_last by a wide margin on held-out k-step
     and 2k-step autoregressive macro rollouts.
  4. Long-Horizon Planning Kill-Test: on 10 held-out 4-room sequential key-door
     maze episodes (optimal path > 50 primitive steps, with a direct-line wall trap),
     flat H=12 Level-0 planning scores < 20% while 2-level H-JEPA on the EXACT SAME
     trained model solves >= 80%.
"""

from __future__ import annotations

import collections
import importlib.util
import random
import time
from typing import Dict, List, Optional, Tuple

import pytest
from awpredict.contracts import WorldModel, conforms

_HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed")


# ---------------------------------------------------------------------------
# Hard Oracle Environment: 4-Room Sequential Key-Door Maze (21x21)
# ---------------------------------------------------------------------------
class FourRoomKeyDoorEnv:
    """21x21 4-room sequential lock-and-key maze with a direct-line dead-end trap.

    Layout (outer walls at row/col 0 and 20; interior dividing walls at row=10, col=10):
      Room 0 (Top-Left, r=1..9, c=1..9):     Key 1 at (2, 2); Door 1 at (5, 10)
      Room 1 (Top-Right, r=1..9, c=11..19):  Key 2 at (2, 18); Door 2 at (10, 15)
      Room 2 (Bot-Right, r=11..19, c=11..19):Key 3 at (18, 18); Door 3 at (15, 10)
      Room 3 (Bot-Left, r=11..19, c=1..9):   Goal cells live here.

    There is NO door between Room 0 and Room 3 (solid wall at row=10, c=1..9).
    Starting in Room 0 near row 7-9 and targeting Room 3 creates a classic
    long-horizon trap: greedy short-horizon planners walk South into the wall,
    while the true path goes clockwise around all 4 rooms (70-95 primitive steps).
    """

    SIZE = 21
    OBS_DIM = 20
    ACTION_DIM = 4
    DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # 0:U, 1:D, 2:L, 3:R

    KEY1 = (2, 2)
    DOOR1 = (5, 10)
    KEY2 = (2, 18)
    DOOR2 = (10, 15)
    KEY3 = (18, 18)
    DOOR3 = (15, 10)

    def __init__(
        self,
        start: Tuple[int, int] = (8, 5),
        goal: Tuple[int, int] = (13, 5),
        init_keys: Tuple[int, int, int] = (0, 0, 0),
        init_doors: Tuple[int, int, int] = (0, 0, 0),
    ) -> None:
        self.start = start
        self.goal = goal
        self.r, self.c = start
        self.k1, self.k2, self.k3 = init_keys
        self.d1, self.d2, self.d3 = init_doors
        self._apply_pickups()

    def reset(
        self,
        start: Optional[Tuple[int, int]] = None,
        goal: Optional[Tuple[int, int]] = None,
        init_keys: Tuple[int, int, int] = (0, 0, 0),
        init_doors: Tuple[int, int, int] = (0, 0, 0),
    ) -> List[float]:
        if start is not None:
            self.start = start
        if goal is not None:
            self.goal = goal
        self.r, self.c = self.start
        self.k1, self.k2, self.k3 = init_keys
        self.d1, self.d2, self.d3 = init_doors
        self._apply_pickups()
        return self.observe()

    def _is_blocked(self, nr: int, nc: int, k1: int, k2: int, k3: int) -> bool:
        if nr <= 0 or nr >= self.SIZE - 1 or nc <= 0 or nc >= self.SIZE - 1:
            return True
        if nr == 10 and nc == 10:
            return True
        if (nr, nc) == self.DOOR1:
            return k1 == 0
        if (nr, nc) == self.DOOR2:
            return k2 == 0
        if (nr, nc) == self.DOOR3:
            return k3 == 0
        if nr == 10 or nc == 10:
            return True
        return False

    def _apply_pickups(self) -> None:
        pos = (self.r, self.c)
        if pos == self.KEY1:
            self.k1 = 1
        elif pos == self.KEY2:
            self.k2 = 1
        elif pos == self.KEY3:
            self.k3 = 1
        if pos == self.DOOR1 and self.k1:
            self.d1 = 1
        elif pos == self.DOOR2 and self.k2:
            self.d2 = 1
        elif pos == self.DOOR3 and self.k3:
            self.d3 = 1

    @classmethod
    def room_of(cls, r: int, c: int) -> int:
        if r < 10 and c < 10:
            return 0
        if r < 10 and c >= 10:
            return 1
        if r >= 10 and c >= 10:
            return 2
        return 3

    def observe_state(
        self,
        r: int,
        c: int,
        keys: Tuple[int, int, int],
        doors: Tuple[int, int, int],
    ) -> List[float]:
        k1, k2, k3 = keys
        d1, d2, d3 = doors
        nr = r / 10.0 - 1.0
        nc = c / 10.0 - 1.0
        room = self.room_of(r, c)
        room_oh = [1.0 if i == room else 0.0 for i in range(4)]
        walls = [
            1.0 if self._is_blocked(r + dr, c + dc, k1, k2, k3) else 0.0
            for dr, dc in self.DELTAS
        ]
        uncollected = set()
        if not k1:
            uncollected.add(self.KEY1)
        if not k2:
            uncollected.add(self.KEY2)
        if not k3:
            uncollected.add(self.KEY3)
        key_adj = [
            1.0 if (r + dr, c + dc) in uncollected else 0.0
            for dr, dc in self.DELTAS
        ]
        return [
            nr,
            nc,
            *room_oh,
            float(k1),
            float(k2),
            float(k3),
            float(d1),
            float(d2),
            float(d3),
            *walls,
            *key_adj,
        ]

    def observe(self) -> List[float]:
        return self.observe_state(
            self.r,
            self.c,
            (self.k1, self.k2, self.k3),
            (self.d1, self.d2, self.d3),
        )

    def goal_obs(self) -> List[float]:
        return self.observe_state(self.goal[0], self.goal[1], (1, 1, 1), (1, 1, 1))

    def step(self, action: int) -> Tuple[List[float], bool]:
        dr, dc = self.DELTAS[int(action) % 4]
        nr, nc = self.r + dr, self.c + dc
        if not self._is_blocked(nr, nc, self.k1, self.k2, self.k3):
            self.r, self.c = nr, nc
            self._apply_pickups()
        done = (self.r, self.c) == self.goal
        return self.observe(), done

    def shortest_path_len(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
    ) -> int:
        """Exact BFS optimal primitive step count on the full key-door state graph."""
        init_k1 = 1 if start == self.KEY1 else 0
        init_state = (start[0], start[1], init_k1, 0, 0)
        q: collections.deque[Tuple[Tuple[int, int, int, int, int], int]] = collections.deque(
            [(init_state, 0)]
        )
        seen = {init_state}
        while q:
            (r, c, k1, k2, k3), dist = q.popleft()
            if (r, c) == goal:
                return dist
            for dr, dc in self.DELTAS:
                nr, nc = r + dr, c + dc
                if self._is_blocked(nr, nc, k1, k2, k3):
                    continue
                nk1 = 1 if (k1 or (nr, nc) == self.KEY1) else 0
                nk2 = 1 if (k2 or (nr, nc) == self.KEY2) else 0
                nk3 = 1 if (k3 or (nr, nc) == self.KEY3) else 0
                nxt = (nr, nc, nk1, nk2, nk3)
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, dist + 1))
        return -1


def _action_toward(
    r: int,
    c: int,
    tr: int,
    tc: int,
    rng: random.Random,
    eps: float = 0.20,
) -> int:
    if rng.random() < eps:
        return rng.randrange(4)
    opts: List[int] = []
    if tr < r:
        opts.append(0)
    elif tr > r:
        opts.append(1)
    if tc < c:
        opts.append(2)
    elif tc > c:
        opts.append(3)
    return rng.choice(opts) if opts else rng.randrange(4)


def _rand_cell_in_room(room: int, rng: random.Random) -> Tuple[int, int]:
    if room == 0:
        return rng.randint(1, 9), rng.randint(1, 9)
    if room == 1:
        return rng.randint(1, 9), rng.randint(11, 19)
    if room == 2:
        return rng.randint(11, 19), rng.randint(11, 19)
    return rng.randint(11, 19), rng.randint(1, 9)


def _collect_exploration_episodes(
    n_episodes: int,
    seed: int = 0,
) -> List[List[Tuple[List[float], int, List[float], bool]]]:
    """Collect diverse exploratory trajectories across all rooms, walls, and key states.

    Combines:
      - Random-walk & dividing-wall/door-boundary exploration (both with and without
        keys) so P0 and P1 learn exact wall geometry and locked vs. unlocked doors.
      - Noisy multi-room exploratory traversals with random detours across all 4 rooms.
    """
    rng = random.Random(seed)
    episodes: List[List[Tuple[List[float], int, List[float], bool]]] = []

    for ep_idx in range(n_episodes):
        env = FourRoomKeyDoorEnv()
        traj: List[Tuple[List[float], int, List[float], bool]] = []

        if ep_idx % 2 == 0:
            # Room-local random walk probing walls & doors both with and without keys
            room = rng.randrange(4)
            if rng.random() < 0.70:
                if room == 0:
                    start = rng.choice([(rng.randint(1, 9), 9), (9, rng.randint(1, 9))])
                elif room == 1:
                    start = rng.choice([(9, rng.randint(11, 19)), (rng.randint(1, 9), 11)])
                elif room == 2:
                    start = rng.choice(
                        [
                            (rng.randint(11, 19), 11),
                            (11, rng.randint(11, 19)),
                            (19, rng.randint(11, 19)),
                        ]
                    )
                else:
                    start = rng.choice([(11, rng.randint(1, 9)), (rng.randint(11, 19), 9)])
            else:
                start = _rand_cell_in_room(room, rng)
            has_own_key = rng.choice([0, 1]) if room < 3 else 1
            k1 = 1 if (room >= 1 or (room == 0 and has_own_key)) else 0
            k2 = 1 if (room >= 2 or (room == 1 and has_own_key)) else 0
            k3 = 1 if (room >= 3 or (room == 2 and has_own_key)) else 0
            d1 = 1 if room >= 1 else 0
            d2 = 1 if room >= 2 else 0
            d3 = 1 if room >= 3 else 0
            obs = env.reset(
                start=start,
                goal=(15, 5),
                init_keys=(k1, k2, k3),
                init_doors=(d1, d2, d3),
            )
            avoid_key = [env.KEY1, env.KEY2, env.KEY3, (-1, -1)][room]
            n_steps = 32
            for s in range(n_steps):
                act = rng.randrange(4)
                if not has_own_key:
                    dr, dc = env.DELTAS[act]
                    if (env.r + dr, env.c + dc) == avoid_key:
                        act = (act + 1) % 4
                nobs, _ = env.step(act)
                traj.append((obs, act, nobs, s == n_steps - 1))
                obs = nobs
        else:
            # Exploratory multi-room traversal with random detours & noisy actions
            start = _rand_cell_in_room(0, rng)
            goal = _rand_cell_in_room(3, rng)
            obs = env.reset(start=start, goal=goal, init_keys=(0, 0, 0), init_doors=(0, 0, 0))
            waypoints: List[Tuple[int, int]] = []
            if rng.random() < 0.3:
                waypoints.append(_rand_cell_in_room(0, rng))
            waypoints.extend([env.KEY1, env.DOOR1, (5, 12)])
            if rng.random() < 0.25:
                waypoints.append(_rand_cell_in_room(1, rng))
            waypoints.extend([env.KEY2, env.DOOR2, (12, 15)])
            if rng.random() < 0.25:
                waypoints.append(_rand_cell_in_room(2, rng))
            waypoints.extend([env.KEY3, env.DOOR3, (15, 8), goal])

            wp_idx = 0
            eps = rng.uniform(0.08, 0.20)
            max_steps = 200
            for s in range(max_steps):
                if wp_idx >= len(waypoints):
                    break
                tr, tc = waypoints[wp_idx]
                act = _action_toward(env.r, env.c, tr, tc, rng, eps=eps)
                nobs, reached_goal = env.step(act)
                if (env.r, env.c) == (tr, tc):
                    wp_idx += 1
                done = (
                    (wp_idx >= len(waypoints))
                    or (s == max_steps - 1)
                    or (reached_goal and wp_idx >= len(waypoints) - 1)
                )
                traj.append((obs, act, nobs, done))
                obs = nobs
                if done:
                    break
            if traj and not traj[-1][3]:
                o, a, no, _ = traj[-1]
                traj[-1] = (o, a, no, True)

        episodes.append(traj)
    return episodes


# 10 held-out (start, goal) pairs with dead-end South wall trap & optimal length > 50
HELD_OUT_EPISODES: List[Tuple[Tuple[int, int], Tuple[int, int]]] = [
    ((8, 5), (12, 5)),
    ((9, 4), (12, 4)),
    ((8, 7), (13, 6)),
    ((7, 6), (12, 7)),
    ((9, 8), (14, 5)),
    ((8, 3), (13, 3)),
    ((7, 8), (15, 4)),
    ((9, 6), (16, 6)),
    ((6, 5), (12, 8)),
    ((8, 8), (17, 3)),
]


@pytest.fixture(scope="module")
def trained_hjepa():
    import torch
    from awpredict.core.hierarchical_jepa import HierarchicalJEPAWorldModel

    torch.manual_seed(7)
    torch.set_num_threads(1)

    model = HierarchicalJEPAWorldModel(
        obs_dim=FourRoomKeyDoorEnv.OBS_DIM,
        action_dim=FourRoomKeyDoorEnv.ACTION_DIM,
        latent_dim=32,
        hidden_dim=112,
        macro_stride=8,
        num_options=32,
        discrete_actions=True,
        sig_lambda=0.25,
        l0_weight=3.0,
        iso_weight=1.5,
        macro_weight=2.0,
        vq_weight=2.0,
        prior_weight=0.5,
        policy_weight=0.8,
        l0_rollout_steps=3,
        lr=2.5e-3,
        batch_size=128,
        buffer_size=28000,
        flat_horizon=12,
        macro_horizon=22,
        macro_beam_width=48,
        macro_branch_k=5,
        min_option_prob=0.05,
        dedup_rms=0.28,
        goal_rms_tol=0.22,
        direct_goal_rms=0.22,
        cem_samples=40,
        kl_beta=0.08,
        device="cpu",
        seed=7,
    )

    train_eps = _collect_exploration_episodes(n_episodes=220, seed=101)
    for ep in train_eps:
        for obs, act, next_obs, done in ep:
            assert model.observe(obs, act, next_obs, done=done)

    t0 = time.perf_counter()
    log = model.train_step(batch_size=128, steps=750)
    train_sec = time.perf_counter() - t0
    assert log is not None

    eval_eps = _collect_exploration_episodes(n_episodes=24, seed=999)
    return model, log, eval_eps, train_sec


@needs_torch
def test_protocol_conformance_and_continuous_mode():
    from awpredict.core.hierarchical_jepa import HierarchicalJEPAWorldModel

    m = HierarchicalJEPAWorldModel(obs_dim=8, action_dim=4, discrete_actions=True)
    assert conforms(m, WorldModel) == []
    assert isinstance(m, WorldModel)
    assert m.ok is True

    # Bad inputs degrade cleanly without raising
    assert m.encode([0.0] * 3) is None
    assert m.predict(None, 0) is None
    assert m.surprise([0.0] * 3, 0, [0.0] * 8) is None
    assert m.plan([0.0] * 8, None) == []
    assert m.load("/nonexistent/path/hjepa.pt") is False

    # Continuous-action mode also conforms and plans cleanly
    mc = HierarchicalJEPAWorldModel(
        obs_dim=6,
        action_dim=2,
        latent_dim=16,
        hidden_dim=32,
        macro_stride=4,
        num_options=8,
        discrete_actions=False,
        cem_iters=2,
        cem_samples=32,
        cem_elites=8,
    )
    assert conforms(mc, WorldModel) == []
    rng = random.Random(7)
    o = [0.0] * 6
    for i in range(40):
        a = [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]
        no = [o[0] + 0.1 * a[0], o[1] + 0.1 * a[1], 0.0, 0.0, 0.0, 0.0]
        assert mc.observe(o, a, no, done=(i == 39))
        o = no
    out = mc.train_step(batch_size=16, steps=5)
    assert out is not None and out["step"] == 5
    plan_c = mc.plan([0.0] * 6, [0.5, 0.5, 0.0, 0.0, 0.0, 0.0], horizon=12)
    assert len(plan_c) == 4 and len(plan_c[0]) == 2


@needs_torch
def test_sigreg_no_collapse_and_simvq_diversity(trained_hjepa):
    import torch

    model, log, eval_eps, _ = trained_hjepa
    obs_list = [tr[0] for ep in eval_eps for tr in ep[::2]]
    z = model.encode(obs_list)
    assert z is not None
    z_std = float(z.std(dim=0).mean().item())
    assert z_std > 0.3, f"Latent representation collapsed: z.std={z_std:.4f}"
    assert log["sigreg"] < 0.25, f"SIGReg too high: {log['sigreg']:.4f}"

    # Verify SimVQ uses diverse macro options across held-out k-step transitions
    k = model.macro_stride
    seen_opts = set()
    for ep in eval_eps:
        for i in range(0, len(ep) - k, 2):
            z0 = model.encode(ep[i][0])
            zk = model.encode(ep[i + k - 1][2])
            idx, _ = model.quantize_macro(z0, zk)
            seen_opts.add(idx)
    assert len(seen_opts) >= 8, f"SimVQ codebook collapsed: only {len(seen_opts)} options used"
    print(f"\n[SIGReg/SimVQ] z_std={z_std:.4f}, sigreg={log['sigreg']:.4f}, active_eval_options={len(seen_opts)}/{model.num_options}")
    assert torch.isfinite(z).all()


@needs_torch
def test_save_load_roundtrip(trained_hjepa, tmp_path):
    import torch
    from awpredict.core.hierarchical_jepa import HierarchicalJEPAWorldModel

    model, _, eval_eps, _ = trained_hjepa
    ckpt = str(tmp_path / "hjepa.ckpt")
    assert model.save(ckpt) is True

    reloaded = HierarchicalJEPAWorldModel(
        obs_dim=model.obs_dim,
        action_dim=model.action_dim,
        latent_dim=model.latent_dim,
        hidden_dim=model.hidden_dim,
        macro_stride=model.macro_stride,
        num_options=model.num_options,
        discrete_actions=model.discrete_actions,
        device="cpu",
        seed=999,
    )
    assert reloaded.load(ckpt) is True
    assert reloaded.step == model.step

    sample_obs = eval_eps[0][0][0]
    sample_next = eval_eps[0][model.macro_stride - 1][2]
    z_a = model.encode(sample_obs)
    z_b = reloaded.encode(sample_obs)
    assert torch.allclose(z_a, z_b, atol=1e-5)

    p0_a = model.predict(z_a, 1)
    p0_b = reloaded.predict(z_b, 1)
    assert torch.allclose(p0_a, p0_b, atol=1e-5)

    opt_idx, _ = model.quantize_macro(z_a, model.encode(sample_next))
    p1_a = model.predict_macro(z_a, opt_idx)
    p1_b = reloaded.predict_macro(z_b, opt_idx)
    assert torch.allclose(p1_a, p1_b, atol=1e-5)

    # Mismatched config or missing path returns False cleanly
    wrong = HierarchicalJEPAWorldModel(obs_dim=model.obs_dim, action_dim=model.action_dim, latent_dim=16)
    assert wrong.load(ckpt) is False
    assert reloaded.load(str(tmp_path / "missing.ckpt")) is False


@needs_torch
def test_macro_predictor_beats_copy_last(trained_hjepa):
    import torch
    import torch.nn.functional as F

    model, _, eval_eps, _ = trained_hjepa
    k = model.macro_stride

    z0_list, zk_list = [], []
    z0_2_list, zk_2_list, z2k_list = [], [], []
    for ep in eval_eps:
        if len(ep) < k:
            continue
        obs_seq = [ep[0][0]] + [tr[2] for tr in ep]
        z_seq = model.encode(obs_seq)
        for i in range(0, len(ep) - k + 1, 2):
            z0_list.append(z_seq[i])
            zk_list.append(z_seq[i + k])
        for i in range(0, len(ep) - 2 * k + 1, 3):
            z0_2_list.append(z_seq[i])
            zk_2_list.append(z_seq[i + k])
            z2k_list.append(z_seq[i + 2 * k])

    z0 = torch.stack(z0_list)
    zk = torch.stack(zk_list)
    opt_idx, _ = model.quantize_macro(z0, zk)
    zk_hat = model.predict_macro(z0, opt_idx)

    p1_mse = float(F.mse_loss(zk_hat, zk).item())
    copy_last_mse = float(F.mse_loss(z0, zk).item())

    # 2-macro-step (2k = 16 primitive steps) autoregressive open-loop rollout
    za = torch.stack(z0_2_list)
    zb = torch.stack(zk_2_list)
    zc = torch.stack(z2k_list)
    idx01, _ = model.quantize_macro(za, zb)
    idx12, _ = model.quantize_macro(zb, zc)
    zb_hat = model.predict_macro(za, idx01)
    zc_hat = model.predict_macro(zb_hat, idx12)

    p1_2step_mse = float(F.mse_loss(zc_hat, zc).item())
    copy_2step_mse = float(F.mse_loss(za, zc).item())

    print(
        f"\n[Macro P1 Held-Out] 1-macro (k={k}): P1_MSE={p1_mse:.4f} vs copy_last={copy_last_mse:.4f} "
        f"({p1_mse / max(copy_last_mse, 1e-8):.2%}) | "
        f"2-macro (2k={2 * k}): P1_MSE={p1_2step_mse:.4f} vs copy_last={copy_2step_mse:.4f} "
        f"({p1_2step_mse / max(copy_2step_mse, 1e-8):.2%})"
    )
    assert p1_mse < 0.35 * copy_last_mse, f"P1 1-macro MSE {p1_mse:.4f} did not beat copy_last {copy_last_mse:.4f}"
    assert p1_2step_mse < 0.50 * copy_2step_mse, (
        f"P1 2-macro rollout MSE {p1_2step_mse:.4f} did not beat copy_last {copy_2step_mse:.4f}"
    )


def _run_episode_with_planner(
    model,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    flat_only: bool,
    max_steps: int = 160,
    replan_every: int = 2,
    flat_horizon: int = 12,
) -> Dict[str, object]:
    env = FourRoomKeyDoorEnv(start=start, goal=goal)
    obs = env.reset(start=start, goal=goal)
    g_obs = env.goal_obs()
    model.reset_plan_state()

    plan_times_ms: List[float] = []
    action_queue: List[int] = []
    solved = False
    steps_taken = 0

    for step_idx in range(max_steps):
        if not action_queue:
            t0 = time.perf_counter()
            if flat_only:
                seq = model.plan_flat(obs, g_obs, horizon=flat_horizon)
            else:
                seq = model.plan(obs, g_obs, flat_only=False)
            plan_times_ms.append((time.perf_counter() - t0) * 1000.0)
            action_queue = list(seq[:replan_every]) if seq else [0]

        act = action_queue.pop(0)
        obs, done = env.step(act)
        steps_taken = step_idx + 1
        if done:
            solved = True
            break

    return {
        "solved": solved,
        "steps": steps_taken,
        "mean_plan_ms": sum(plan_times_ms) / max(1, len(plan_times_ms)),
        "final_pos": (env.r, env.c),
        "keys": (env.k1, env.k2, env.k3),
    }


@needs_torch
def test_long_horizon_planning_kill_test(trained_hjepa):
    model, _, _, train_sec = trained_hjepa
    env_probe = FourRoomKeyDoorEnv()

    opt_lengths: List[int] = []
    flat_results: List[Dict[str, object]] = []
    hjepa_results: List[Dict[str, object]] = []

    for start, goal in HELD_OUT_EPISODES:
        opt_len = env_probe.shortest_path_len(start, goal)
        assert opt_len > 50, f"Episode {start}->{goal} too short: opt_len={opt_len}"
        opt_lengths.append(opt_len)

        flat_res = _run_episode_with_planner(
            model,
            start=start,
            goal=goal,
            flat_only=True,
            max_steps=140,
            replan_every=2,
            flat_horizon=12,
        )
        hjepa_res = _run_episode_with_planner(
            model,
            start=start,
            goal=goal,
            flat_only=False,
            max_steps=140,
            replan_every=2,
        )
        flat_results.append(flat_res)
        hjepa_results.append(hjepa_res)

    flat_solved = sum(1 for r in flat_results if r["solved"])
    hjepa_solved = sum(1 for r in hjepa_results if r["solved"])
    n_ep = len(HELD_OUT_EPISODES)
    flat_rate = flat_solved / n_ep
    hjepa_rate = hjepa_solved / n_ep
    mean_flat_ms = sum(float(r["mean_plan_ms"]) for r in flat_results) / n_ep
    mean_hjepa_ms = sum(float(r["mean_plan_ms"]) for r in hjepa_results) / n_ep
    solved_steps = [int(r["steps"]) for r in hjepa_results if r["solved"]]
    avg_solved_steps = sum(solved_steps) / max(1, len(solved_steps))

    print(
        f"\n[Long-Horizon Kill-Test] train={train_sec:.2f}s | "
        f"opt_len={min(opt_lengths)}..{max(opt_lengths)} (mean {sum(opt_lengths)/n_ep:.1f}) | "
        f"Flat(H=12): {flat_solved}/{n_ep} ({flat_rate:.0%}, {mean_flat_ms:.2f} ms/plan) | "
        f"H-JEPA(2-level): {hjepa_solved}/{n_ep} ({hjepa_rate:.0%}, {mean_hjepa_ms:.2f} ms/plan, "
        f"avg_steps={avg_solved_steps:.1f})"
    )
    for i, ((s, g), ol, fr, hr) in enumerate(
        zip(HELD_OUT_EPISODES, opt_lengths, flat_results, hjepa_results)
    ):
        print(
            f"  ep{i}: {s}->{g} (opt={ol}) | "
            f"flat={'OK' if fr['solved'] else 'FAIL'}@{fr['final_pos']} keys={fr['keys']} | "
            f"hjepa={'OK' if hr['solved'] else 'FAIL'} in {hr['steps']} steps @{hr['final_pos']} keys={hr['keys']}"
        )

    assert flat_rate < 0.20, f"Flat H=12 solved too many ({flat_solved}/{n_ep}); task is not genuinely long-horizon"
    assert hjepa_rate >= 0.80, f"H-JEPA solved only {hjepa_solved}/{n_ep} (need >= 80%)"
