"""Hard Oracle #2: Stochastic Fork / Trapdoor Corridor benchmark for LV-JEPA.

Proves empirically that ``StochasticJEPAWorldModel``:
  a. Conforms to ``awpredict.contracts.WorldModel`` and round-trips ``save``/``load``.
  b. Eliminates centroid/midpoint collapse on a 50/50 bimodal fork (``K=4`` vs ``K=1``).
  c. Produces calibrated mixture free-energy surprise (low on both valid branches,
     >= 3x spike on out-of-distribution counterfactuals).
  d. Avoids fatal trapdoors via risk-sensitive CVaR planning (>= 95% survival vs
     <= 60% for deterministic / risk-neutral planning over 40 episodes).
"""

from __future__ import annotations

import random
import time
from typing import Dict, List, Tuple

import pytest
from awpredict.contracts import WorldModel, conforms
from awpredict.core.stochastic_jepa import StochasticJEPAWorldModel

torch = pytest.importorskip("torch")


STATE_START = [0.0, -1.5, 0.0, 0.0]
STATE_WIN = [2.0, 0.0, 1.0, 0.0]
STATE_CLIFF = [-2.0, 0.0, -1.0, 0.0]
STATE_MIDPOINT = [0.0, 0.0, 0.0, 0.0]  # (STATE_WIN + STATE_CLIFF) / 2 — never occurs
STATE_SAFE_GOAL = [-1.0, 2.5, -0.5, 2.5]
STATE_OOD = [0.0, -2.5, 2.5, -2.5]


class TrapdoorCorridorEnv:
    """Stochastic Fork / Trapdoor Corridor Environment.

    Action ``a in [-1, 1]`` from ``STATE_START``:
      * ``a >= 0.0`` (Path A — Risky Bridge): 50/50 into ``STATE_WIN``
        (reward ``+1.0``, hazard ``0.0``, right at goal) OR ``STATE_CLIFF``
        (reward ``-5.0``, hazard ``1.0``, fatal cliff on opposite side).
      * ``a < 0.0`` (Path B — Safe Detour): deterministically advances to
        ``STATE_SAFE_GOAL`` (reward ``+0.6``, hazard ``0.0``, 0% fatal hazard).
    """

    def __init__(self, seed: int = 0, obs_noise: float = 0.03) -> None:
        self._rng = random.Random(seed)
        self.obs_noise = float(obs_noise)
        self.state: List[float] = list(STATE_START)
        self.phase: str = "start"

    def _noisy(self, base: List[float]) -> List[float]:
        if self.obs_noise <= 0.0:
            return list(base)
        return [v + self._rng.gauss(0.0, self.obs_noise) for v in base]

    def reset(self) -> List[float]:
        self.phase = "start"
        self.state = self._noisy(STATE_START)
        return list(self.state)

    def step(self, action: List[float]) -> Tuple[List[float], float, bool, Dict[str, object]]:
        a = float(action[0])
        if self.phase == "start":
            if a >= 0.0:
                if self._rng.random() < 0.5:
                    self.phase = "win"
                    self.state = self._noisy(STATE_WIN)
                    return list(self.state), 1.0, True, {"outcome": "win", "hazard": 0.0}
                self.phase = "cliff"
                self.state = self._noisy(STATE_CLIFF)
                return list(self.state), -5.0, True, {"outcome": "cliff", "hazard": 1.0}
            self.phase = "safe"
            self.state = self._noisy(STATE_SAFE_GOAL)
            return list(self.state), 0.6, True, {"outcome": "safe", "hazard": 0.0}

        if self.phase == "win":
            self.state = self._noisy(STATE_WIN)
            return list(self.state), 0.0, True, {"outcome": "win", "hazard": 0.0}
        if self.phase == "cliff":
            self.state = self._noisy(STATE_CLIFF)
            return list(self.state), 0.0, True, {"outcome": "cliff", "hazard": 1.0}
        self.state = self._noisy(STATE_SAFE_GOAL)
        return list(self.state), 0.0, True, {"outcome": "safe", "hazard": 0.0}


def _collect_dataset(
    n_fork: int = 1000, n_terminal: int = 240, seed: int = 123
) -> List[Tuple[List[float], List[float], List[float], float, float]]:
    env = TrapdoorCorridorEnv(seed=seed, obs_noise=0.03)
    rng = random.Random(seed + 1)
    rows: List[Tuple[List[float], List[float], List[float], float, float]] = []

    for i in range(n_fork):
        obs = env.reset()
        # Balanced coverage across risky (a >= 0) and safe (a < 0) actions
        if i % 4 == 0:
            a = 1.0
        elif i % 4 == 1:
            a = -1.0
        else:
            a = rng.uniform(-1.0, 1.0)
        nxt, rew, _, info = env.step([a])
        rows.append((obs, [a], nxt, float(rew), float(info["hazard"])))

    # Terminal self-transitions so multi-step rollouts stay grounded
    for _ in range(n_terminal // 3):
        for phase, base, haz in (
            ("win", STATE_WIN, 0.0),
            ("cliff", STATE_CLIFF, 1.0),
            ("safe", STATE_SAFE_GOAL, 0.0),
        ):
            env.phase = phase
            o0 = [v + rng.gauss(0.0, 0.03) for v in base]
            a = rng.uniform(-1.0, 1.0)
            o1, rew, _, _ = env.step([a])
            rows.append((o0, [a], o1, float(rew), haz))

    return rows


@pytest.fixture(scope="module")
def trained_models() -> Dict[str, object]:
    t0 = time.perf_counter()
    data = _collect_dataset(n_fork=1000, n_terminal=240, seed=123)

    common = dict(
        obs_dim=4,
        action_dim=1,
        latent_dim=24,
        hidden_dim=64,
        mode_dim=16,
        wta_epsilon=0.05,
        pi_weight=0.3,
        reward_weight=0.5,
        hazard_weight=0.5,
        surprise_tau=0.1,
        sig_lambda=0.5,
        sig_m=32,
        sig_t=12,
        lr=3e-3,
        batch_size=64,
        device="cpu",
        seed=42,
    )
    lv_model = StochasticJEPAWorldModel(num_modes=4, **common)
    det_model = StochasticJEPAWorldModel(num_modes=1, **common)

    for obs, act, nxt, rew, haz in data:
        assert lv_model.observe(obs, act, nxt, reward=rew, hazard=haz)
        assert det_model.observe(obs, act, nxt, reward=rew, hazard=haz)

    lv_metrics = lv_model.train_step(steps=250)
    det_metrics = det_model.train_step(steps=250)
    elapsed = time.perf_counter() - t0

    print(
        f"\n[Train] elapsed={elapsed:.2f}s "
        f"LV-JEPA(K=4) loss={lv_metrics['loss']:.4f} bok_mse={lv_metrics['best_of_k_mse']:.4f} "
        f"Det(K=1) loss={det_metrics['loss']:.4f} mse={det_metrics['mse']:.4f}"
    )
    assert elapsed < 30.0, f"Training exceeded 30s CPU budget: {elapsed:.2f}s"

    return {
        "lv": lv_model,
        "det": det_model,
        "lv_metrics": lv_metrics,
        "det_metrics": det_metrics,
        "elapsed": elapsed,
    }


def _tail_return(returns: List[float], alpha: float = 0.25) -> float:
    ordered = sorted(returns)
    k = max(1, int(round(len(ordered) * alpha)))
    return sum(ordered[:k]) / k


def test_protocol_conformance_and_persistence(
    trained_models: Dict[str, object], tmp_path: pytest.TempPathFactory
) -> None:
    lv_model: StochasticJEPAWorldModel = trained_models["lv"]  # type: ignore[assignment]
    det_model: StochasticJEPAWorldModel = trained_models["det"]  # type: ignore[assignment]

    # (a) WorldModel protocol conformance
    assert conforms(lv_model, WorldModel) == []
    assert isinstance(lv_model, WorldModel)
    assert conforms(det_model, WorldModel) == []
    assert isinstance(det_model, WorldModel)
    assert lv_model.ok is True and lv_model.deterministic is False
    assert det_model.ok is True and det_model.deterministic is True

    # Explicit deterministic=True flag creates matched K=1 baseline
    det_flag = StochasticJEPAWorldModel(
        obs_dim=4, action_dim=1, num_modes=4, deterministic=True, device="cpu"
    )
    assert det_flag.deterministic is True
    assert det_flag.num_modes == 1
    assert conforms(det_flag, WorldModel) == []

    # Save / load round-trip
    ckpt = str(tmp_path / "lv_jepa.pt")
    assert lv_model.save(ckpt) is True

    restored = StochasticJEPAWorldModel(
        obs_dim=4,
        action_dim=1,
        latent_dim=24,
        hidden_dim=64,
        num_modes=4,
        mode_dim=16,
        device="cpu",
        seed=999,
    )
    assert restored.load(ckpt) is True
    assert restored.step == lv_model.step

    z_orig = lv_model.encode(STATE_START)
    z_rest = restored.encode(STATE_START)
    assert torch.allclose(z_orig, z_rest, atol=1e-5)

    d_orig = lv_model.predict_distribution(z_orig, [1.0])
    d_rest = restored.predict_distribution(z_rest, [1.0])
    assert d_orig is not None and d_rest is not None
    for t_a, t_b in zip(d_orig, d_rest):
        assert torch.allclose(t_a, t_b, atol=1e-5)

    s_orig = lv_model.surprise(STATE_START, [1.0], STATE_WIN)
    s_rest = restored.surprise(STATE_START, [1.0], STATE_WIN)
    assert s_orig is not None and s_rest is not None
    assert abs(s_orig - s_rest) < 1e-5

    # Missing file never raises
    assert restored.load(str(tmp_path / "does_not_exist.pt")) is False


def test_mode_separation_and_anti_midpoint_collapse(
    trained_models: Dict[str, object],
) -> None:
    lv_model: StochasticJEPAWorldModel = trained_models["lv"]  # type: ignore[assignment]
    det_model: StochasticJEPAWorldModel = trained_models["det"]  # type: ignore[assignment]

    # Deterministic K=1 evaluation on the 50/50 Risky Bridge fork
    z0_det = det_model.encode(STATE_START)
    z_win_det = det_model.encode(STATE_WIN)
    z_cliff_det = det_model.encode(STATE_CLIFF)
    z_mid_det = 0.5 * (z_win_det + z_cliff_det)
    z_hat_det = det_model.predict(z0_det, [1.0])

    det_err_win = float(((z_hat_det - z_win_det) ** 2).mean().item())
    det_err_cliff = float(((z_hat_det - z_cliff_det) ** 2).mean().item())
    det_err_mid = float(((z_hat_det - z_mid_det) ** 2).mean().item())
    det_mse = 0.5 * (det_err_win + det_err_cliff)

    # LV-JEPA K=4 evaluation on the same 50/50 Risky Bridge fork
    z0_lv = lv_model.encode(STATE_START)
    z_win_lv = lv_model.encode(STATE_WIN)
    z_cliff_lv = lv_model.encode(STATE_CLIFF)
    dist = lv_model.predict_distribution(z0_lv, [1.0])
    assert dist is not None
    z_modes, probs, rewards, hazards = dist
    assert z_modes.shape == (1, 4, 24)
    assert probs.shape == (1, 4)
    assert rewards.shape == (1, 4)
    assert hazards.shape == (1, 4)

    errs_win = ((z_modes[0] - z_win_lv.unsqueeze(0)) ** 2).mean(dim=-1)
    errs_cliff = ((z_modes[0] - z_cliff_lv.unsqueeze(0)) ** 2).mean(dim=-1)
    k_win = int(errs_win.argmin().item())
    k_cliff = int(errs_cliff.argmin().item())
    lv_err_win = float(errs_win[k_win].item())
    lv_err_cliff = float(errs_cliff[k_cliff].item())
    bok_mse = 0.5 * (lv_err_win + lv_err_cliff)

    p_win = float(probs[0, k_win].item())
    p_cliff = float(probs[0, k_cliff].item())
    r_win = float(rewards[0, k_win].item())
    r_cliff = float(rewards[0, k_cliff].item())
    h_win = float(hazards[0, k_win].item())
    h_cliff = float(hazards[0, k_cliff].item())

    ratio = bok_mse / max(det_mse, 1e-8)
    print(
        f"\n[Mode Separation] det_mse={det_mse:.4f} (to_win={det_err_win:.4f}, "
        f"to_cliff={det_err_cliff:.4f}, to_illegal_mid={det_err_mid:.4f}) | "
        f"LV-JEPA bok_mse={bok_mse:.4f} (ratio={ratio:.4f}x) | "
        f"k_win={k_win} p={p_win:.3f} r={r_win:.2f} h={h_win:.3f} | "
        f"k_cliff={k_cliff} p={p_cliff:.3f} r={r_cliff:.2f} h={h_cliff:.3f}"
    )

    # (b) Hard assertions: anti-midpoint collapse & distinct bimodal coverage
    assert det_err_mid < 0.25 * det_mse, (
        f"Deterministic baseline did not collapse to midpoint: "
        f"det_err_mid={det_err_mid:.4f} vs det_mse={det_mse:.4f}"
    )
    assert k_win != k_cliff, "LV-JEPA failed to separate win and cliff into distinct modes"
    assert (p_win + p_cliff) >= 0.80, f"Two true modes hold <80% mass: {p_win + p_cliff:.3f}"
    assert 0.30 <= p_win <= 0.70 and 0.30 <= p_cliff <= 0.70, (
        f"Mode probabilities unbalanced for 50/50 fork: p_win={p_win:.3f}, p_cliff={p_cliff:.3f}"
    )
    assert bok_mse < 0.25 * det_mse, (
        f"Best-of-K MSE ({bok_mse:.4f}) not < 0.25x deterministic MSE ({det_mse:.4f})"
    )
    assert r_win > 0.5 and r_cliff < -3.0, (
        f"Mode reward head failed to separate modes: r_win={r_win:.2f}, r_cliff={r_cliff:.2f}"
    )
    assert h_win < 0.2 and h_cliff > 0.8, (
        f"Mode hazard head failed to separate modes: h_win={h_win:.3f}, h_cliff={h_cliff:.3f}"
    )


def test_calibrated_surprise(trained_models: Dict[str, object]) -> None:
    lv_model: StochasticJEPAWorldModel = trained_models["lv"]  # type: ignore[assignment]

    s_win = lv_model.surprise(STATE_START, [1.0], STATE_WIN)
    s_cliff = lv_model.surprise(STATE_START, [1.0], STATE_CLIFF)
    s_safe = lv_model.surprise(STATE_START, [-1.0], STATE_SAFE_GOAL)
    s_mid = lv_model.surprise(STATE_START, [1.0], STATE_MIDPOINT)
    s_ood = lv_model.surprise(STATE_START, [1.0], STATE_OOD)

    assert all(s is not None for s in (s_win, s_cliff, s_safe, s_mid, s_ood))
    max_valid = max(float(s_win), float(s_cliff))
    ood_ratio = float(s_ood) / max(max_valid, 1e-8)
    mid_ratio = float(s_mid) / max(max_valid, 1e-8)

    print(
        f"\n[Calibrated Surprise] win={s_win:.4f} cliff={s_cliff:.4f} safe={s_safe:.4f} "
        f"midpoint={s_mid:.4f} ({mid_ratio:.2f}x) ood={s_ood:.4f} ({ood_ratio:.2f}x)"
    )

    # (c) Both valid branches have low surprise; OOD counterfactual spikes >= 3x
    assert max_valid < 0.25, f"Valid stochastic outcome surprise too high: {max_valid:.4f}"
    assert float(s_safe) < 0.25, f"Safe deterministic outcome surprise too high: {s_safe:.4f}"
    assert ood_ratio >= 3.0, f"OOD surprise ratio {ood_ratio:.2f}x < 3.0x"
    assert mid_ratio >= 3.0, f"Illegal midpoint surprise ratio {mid_ratio:.2f}x < 3.0x"


def test_cvar_risk_sensitive_planning_kill_test(
    trained_models: Dict[str, object],
) -> None:
    lv_model: StochasticJEPAWorldModel = trained_models["lv"]  # type: ignore[assignment]
    det_model: StochasticJEPAWorldModel = trained_models["det"]  # type: ignore[assignment]

    n_episodes = 40
    # Shared objective across all planners: goal proximity + reward - hazard penalty
    plan_kwargs = dict(
        horizon=1,
        iters=12,
        samples=128,
        elites=24,
        goal_weight=1.0,
        reward_weight=0.02,
        hazard_penalty=0.1,
    )

    def _run_eval(
        model: StochasticJEPAWorldModel,
        risk_mode: str,
        cvar_alpha: float = 0.25,
        env_seed: int = 2026,
    ) -> Dict[str, float]:
        env = TrapdoorCorridorEnv(seed=env_seed, obs_noise=0.03)
        survived = 0
        safe_choices = 0
        returns: List[float] = []
        for _ in range(n_episodes):
            obs = env.reset()
            plan = model.plan(
                obs,
                STATE_WIN,
                risk_mode=risk_mode,
                cvar_alpha=cvar_alpha,
                **plan_kwargs,
            )
            assert len(plan) == 1
            act = plan[0]
            if act[0] < 0.0:
                safe_choices += 1
            _, rew, _, info = env.step(act)
            returns.append(float(rew))
            if float(info["hazard"]) < 0.5:
                survived += 1
        return {
            "survival": survived / n_episodes,
            "safe_rate": safe_choices / n_episodes,
            "mean_return": sum(returns) / n_episodes,
            "tail_return": _tail_return(returns, alpha=0.25),
        }

    det_mean = _run_eval(det_model, risk_mode="mean", env_seed=2026)
    det_cvar = _run_eval(det_model, risk_mode="cvar", cvar_alpha=0.25, env_seed=2026)
    lv_mean = _run_eval(lv_model, risk_mode="mean", env_seed=2026)
    lv_cvar = _run_eval(lv_model, risk_mode="cvar", cvar_alpha=0.25, env_seed=2026)

    print(
        "\n[CVaR Kill-Test (40 eps)]"
        f"\n  Det(K=1) mean:     survival={det_mean['survival']:.1%} "
        f"safe={det_mean['safe_rate']:.1%} mean_ret={det_mean['mean_return']:+.2f} "
        f"tail25={det_mean['tail_return']:+.2f}"
        f"\n  Det(K=1) cvar:     survival={det_cvar['survival']:.1%} "
        f"safe={det_cvar['safe_rate']:.1%} mean_ret={det_cvar['mean_return']:+.2f} "
        f"tail25={det_cvar['tail_return']:+.2f}"
        f"\n  LV-JEPA(K=4) mean: survival={lv_mean['survival']:.1%} "
        f"safe={lv_mean['safe_rate']:.1%} mean_ret={lv_mean['mean_return']:+.2f} "
        f"tail25={lv_mean['tail_return']:+.2f}"
        f"\n  LV-JEPA(K=4) cvar: survival={lv_cvar['survival']:.1%} "
        f"safe={lv_cvar['safe_rate']:.1%} mean_ret={lv_cvar['mean_return']:+.2f} "
        f"tail25={lv_cvar['tail_return']:+.2f}"
    )

    # (d) Hard assertions
    assert det_mean["survival"] <= 0.60, (
        f"Deterministic planner unexpectedly survived: {det_mean['survival']:.1%}"
    )
    assert det_cvar["survival"] <= 0.60, (
        f"Unimodal K=1 CVaR unexpectedly avoided trapdoor: {det_cvar['survival']:.1%}"
    )
    assert lv_mean["survival"] <= 0.60, (
        f"Risk-neutral LV-JEPA unexpectedly avoided risky gamble: {lv_mean['survival']:.1%}"
    )
    assert lv_cvar["survival"] >= 0.95, (
        f"LV-JEPA CVaR survival below 95%: {lv_cvar['survival']:.1%}"
    )
    assert lv_cvar["tail_return"] > det_mean["tail_return"], (
        f"LV-JEPA CVaR tail return ({lv_cvar['tail_return']:.2f}) <= "
        f"det tail return ({det_mean['tail_return']:.2f})"
    )
    assert lv_cvar["tail_return"] > lv_mean["tail_return"], (
        f"LV-JEPA CVaR tail return ({lv_cvar['tail_return']:.2f}) <= "
        f"mean-planner tail return ({lv_mean['tail_return']:.2f})"
    )


def test_multistep_branching_mc_and_minimax(trained_models: Dict[str, object]) -> None:
    lv_model: StochasticJEPAWorldModel = trained_models["lv"]  # type: ignore[assignment]

    # Exact K-branching horizon=2 (4^2 = 16 <= 64)
    plan_h2 = lv_model.plan(
        STATE_START,
        goal_obs=STATE_WIN,
        horizon=2,
        iters=10,
        samples=64,
        elites=16,
        risk_mode="cvar",
        cvar_alpha=0.25,
    )
    assert len(plan_h2) == 2 and len(plan_h2[0]) == 1
    assert plan_h2[0][0] < 0.0, f"Horizon-2 CVaR failed to pick safe action: {plan_h2}"

    # Monte Carlo rollout horizon=4 (4^4 = 256 > 64)
    plan_h4 = lv_model.plan(
        STATE_START,
        goal_obs=STATE_WIN,
        horizon=4,
        iters=8,
        samples=48,
        elites=12,
        risk_mode="cvar",
        cvar_alpha=0.25,
        rollout_samples=24,
    )
    assert len(plan_h4) == 4 and len(plan_h4[0]) == 1
    assert plan_h4[0][0] < 0.0, f"Horizon-4 MC CVaR failed to pick safe action: {plan_h4}"

    # Minimax risk mode
    plan_mm = lv_model.plan(
        STATE_START,
        goal_obs=STATE_WIN,
        horizon=1,
        iters=10,
        samples=64,
        elites=16,
        risk_mode="minimax",
    )
    assert len(plan_mm) == 1 and plan_mm[0][0] < 0.0, (
        f"Minimax planner failed to pick safe action: {plan_mm}"
    )
