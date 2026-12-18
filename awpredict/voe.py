"""Violation-of-Expectation (VoE) causal counterfactual & online TTT benchmark.

Tests whether a JEPA world model detects a mid-episode rule mutation via a
1-step latent surprise spike and adapts via OnlineLRController-modulated
test-time training (TTT) within K steps — strictly outperforming a frozen
counterfactual branch started from the exact same t_mut model snapshot.

Torch and numpy are imported lazily inside functions so CLI/module imports stay
lightweight. Never mutates external/remote world-model services.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

_BG = 5
_BLOCK = 14
_BLOCK_SIZE = 3

_RULE_PRE: Dict[str, Tuple[int, int]] = {
    "ACTION1": (-1, 0),
    "ACTION2": (1, 0),
    "ACTION3": (0, -1),
    "ACTION4": (0, 1),
}

_RULE_POST: Dict[str, Tuple[int, int]] = {
    "ACTION1": (1, 0),
    "ACTION2": (-1, 0),
    "ACTION3": (0, 1),
    "ACTION4": (0, -1),
}


@contextlib.contextmanager
def _scoped_env(overrides: Dict[str, str]) -> Iterator[None]:
    saved = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _make_grid(np: Any, grid_size: int, y: int, x: int) -> List[List[int]]:
    g = np.full((grid_size, grid_size), _BG, dtype=int)
    g[y : y + _BLOCK_SIZE, x : x + _BLOCK_SIZE] = _BLOCK
    return g.tolist()


def _step_pos(
    y: int,
    x: int,
    action: str,
    rule: Dict[str, Tuple[int, int]],
    grid_size: int,
) -> Tuple[int, int]:
    dy, dx = rule[action]
    hi = grid_size - _BLOCK_SIZE
    return min(max(y + dy, 0), hi), min(max(x + dx, 0), hi)


def _cell_accuracy(np: Any, pred_grid: Any, true_grid: Any) -> float:
    if pred_grid is None or true_grid is None:
        return 0.0
    p = np.asarray(pred_grid, dtype=np.int64)
    t = np.asarray(true_grid, dtype=np.int64)
    if p.shape != t.shape or t.size == 0:
        return 0.0
    return float(np.mean(p == t))


def _non_clamped_walk(
    rng: Any,
    start_y: int,
    start_x: int,
    length: int,
    rule: Dict[str, Tuple[int, int]],
    grid_size: int,
) -> List[Tuple[int, int, str, int, int]]:
    """Sample a deterministic action sequence where every move stays inside bounds."""
    actions = sorted(rule)
    y, x = start_y, start_x
    out: List[Tuple[int, int, str, int, int]] = []
    for _ in range(length):
        valid = []
        for a in actions:
            ny, nx = _step_pos(y, x, a, rule, grid_size)
            if (ny, nx) != (y, x):
                valid.append((a, ny, nx))
        if not valid:
            a = actions[int(rng.integers(0, len(actions)))]
            ny, nx = _step_pos(y, x, a, rule, grid_size)
        else:
            a, ny, nx = valid[int(rng.integers(0, len(valid)))]
        out.append((y, x, a, ny, nx))
        y, x = ny, nx
    return out


def compute_voe_summary(
    trace: Sequence[Dict[str, Any]],
    t_mut: int,
    *,
    frozen_post_surprise: Optional[float] = None,
    frozen_post_cell_acc: Optional[float] = None,
    post_ttt_eval_surprise: Optional[float] = None,
    post_ttt_eval_cell_acc: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute pure-Python/numpy VoE spike & collapse metrics from a step trace."""
    pre = [
        float(r["surprise"]) for r in trace if int(r["t"]) < t_mut and r.get("surprise") is not None
    ]
    post = [r for r in trace if int(r["t"]) >= t_mut and r.get("surprise") is not None]

    pre_mean = sum(pre) / len(pre) if pre else 0.0
    spike_vals = [float(r["surprise"]) for r in post[: min(3, len(post))]]
    spike_max = max(spike_vals) if spike_vals else 0.0
    spike_mean = sum(spike_vals) / len(spike_vals) if spike_vals else 0.0

    tail_rows = post[-min(5, len(post)) :] if post else []
    tail_surp = sum(float(r["surprise"]) for r in tail_rows) / len(tail_rows) if tail_rows else 0.0
    tail_acc_vals = [float(r["cell_acc"]) for r in tail_rows if r.get("cell_acc") is not None]
    tail_acc = sum(tail_acc_vals) / len(tail_acc_vals) if tail_acc_vals else 0.0

    final_surp = post_ttt_eval_surprise if post_ttt_eval_surprise is not None else tail_surp
    final_acc = post_ttt_eval_cell_acc if post_ttt_eval_cell_acc is not None else tail_acc

    if frozen_post_surprise is None:
        frz_vals = [
            float(r["frozen_surprise"]) for r in tail_rows if r.get("frozen_surprise") is not None
        ]
        frozen_post_surprise = sum(frz_vals) / len(frz_vals) if frz_vals else spike_mean
    if frozen_post_cell_acc is None:
        frz_acc = [
            float(r["frozen_cell_acc"]) for r in tail_rows if r.get("frozen_cell_acc") is not None
        ]
        frozen_post_cell_acc = sum(frz_acc) / len(frz_acc) if frz_acc else 0.0

    spike_ratio = spike_max / max(pre_mean, 1e-9)
    collapse_ratio = final_surp / max(spike_max, 1e-9)

    threshold = 0.75 * spike_max
    rec_k = len(post)
    for idx, row in enumerate(post):
        if idx >= 3 and float(row["surprise"]) <= threshold:
            rec_k = idx + 1
            break

    lrs = [float(r["lr"]) for r in post if r.get("lr") is not None]
    lr_factors = [float(r["lr_factor"]) for r in post if r.get("lr_factor") is not None]

    return {
        "t_mut": int(t_mut),
        "k_adapt": int(len(post)),
        "pre_mut_surprise": float(pre_mean),
        "spike_surprise": float(spike_max),
        "spike_window_mean": float(spike_mean),
        "spike_ratio": float(spike_ratio),
        "post_ttt_surprise": float(final_surp),
        "post_ttt_tail_surprise": float(tail_surp),
        "collapse_ratio": float(collapse_ratio),
        "recovery_steps_k": int(rec_k),
        "post_ttt_cell_acc": float(final_acc),
        "frozen_post_surprise": float(frozen_post_surprise),
        "frozen_post_cell_acc": float(frozen_post_cell_acc),
        "peak_lr": float(max(lrs)) if lrs else 0.0,
        "peak_lr_factor": float(max(lr_factors)) if lr_factors else 1.0,
        "spike_detected": bool(spike_ratio > 1.25),
        "collapsed": bool(post and spike_max > 0.0 and collapse_ratio < 0.75),
        "ttt_beats_frozen": bool(
            final_surp < frozen_post_surprise and final_acc > frozen_post_cell_acc
        ),
    }


def _snapshot_model(model: Any, ctl: Any) -> Dict[str, Any]:
    game_emb = getattr(model, "game_emb", None)
    return {
        "predictor": copy.deepcopy(model.predictor.state_dict()),
        "decoder": copy.deepcopy(model.decoder.state_dict()),
        "game_emb": copy.deepcopy(game_emb.state_dict()) if game_emb is not None else None,
        "opt": copy.deepcopy(model._opt.state_dict()) if model._opt is not None else None,
        "dec_opt": copy.deepcopy(model._dec_opt.state_dict())
        if getattr(model, "_dec_opt", None) is not None
        else None,
        "lr": float(model.lr),
        "sig_lambda": float(model.sig_lambda),
        "ctl_mse_ema": ctl._mse_ema,
        "ctl_steps": int(ctl._steps),
    }


def _restore_model(model: Any, ctl: Any, snap: Dict[str, Any]) -> None:
    model.predictor.load_state_dict(copy.deepcopy(snap["predictor"]))
    model.decoder.load_state_dict(copy.deepcopy(snap["decoder"]))
    game_emb = getattr(model, "game_emb", None)
    if snap.get("game_emb") is not None and game_emb is not None:
        game_emb.load_state_dict(copy.deepcopy(snap["game_emb"]))
    if snap["opt"] is not None and model._opt is not None:
        model._opt.load_state_dict(copy.deepcopy(snap["opt"]))
    if snap["dec_opt"] is not None and getattr(model, "_dec_opt", None) is not None:
        model._dec_opt.load_state_dict(copy.deepcopy(snap["dec_opt"]))
    model.lr = float(snap["lr"])
    model.sig_lambda = float(snap["sig_lambda"])
    ctl._mse_ema = snap["ctl_mse_ema"]
    ctl._steps = int(snap["ctl_steps"])
    ctl.restore()


def run_voe_counterfactual(
    *,
    seed: int = 0,
    grid_size: int = 16,
    pretrain_steps: int = 1000,
    t_mut: int = 10,
    k_adapt: int = 48,
    eval_steps: int = 16,
    device: str = "cpu",
    dch: int = 16,
) -> Dict[str, Any]:
    """Run paired Violation-of-Expectation counterfactual benchmark."""
    import numpy as np
    import torch

    from .core import lewm
    from .training.online import OnlineLRController

    if not lewm._TORCH_OK:
        raise RuntimeError("torch is required for run_voe_counterfactual")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    _prev_cudnn_det = torch.backends.cudnn.deterministic
    _prev_cudnn_bench = torch.backends.cudnn.benchmark
    _prev_det_algos = torch.are_deterministic_algorithms_enabled()
    _prev_det_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    _prev_cublas_ws = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if not _prev_cublas_ws:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        return _run_voe_counterfactual_impl(
            seed=seed,
            grid_size=grid_size,
            pretrain_steps=pretrain_steps,
            t_mut=t_mut,
            k_adapt=k_adapt,
            eval_steps=eval_steps,
            device=device,
            dch=dch,
            np=np,
            torch=torch,
            lewm=lewm,
            online_lr_cls=OnlineLRController,
        )
    finally:
        torch.use_deterministic_algorithms(_prev_det_algos, warn_only=_prev_det_warn)
        torch.backends.cudnn.deterministic = _prev_cudnn_det
        torch.backends.cudnn.benchmark = _prev_cudnn_bench
        if _prev_cublas_ws is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = _prev_cublas_ws


def _run_voe_counterfactual_impl(
    *,
    seed: int,
    grid_size: int,
    pretrain_steps: int,
    t_mut: int,
    k_adapt: int,
    eval_steps: int,
    device: str,
    dch: int,
    np: Any,
    torch: Any,
    lewm: Any,
    online_lr_cls: Any,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    hi = grid_size - _BLOCK_SIZE
    actions = sorted(_RULE_PRE)

    with _scoped_env(
        {
            "ARC_WM_SPATIAL": "1",
            "ARC_WM_DCH": str(dch),
            "ARC_WM_BATCH": "32",
            "ARC_WM_FREEZE_ENCODER": "0",
            "ARC_WM_PRED_CE_LAMBDA": "1.0",
            "ARC_WM_SIGREG_LAMBDA": "0.1",
            "ARC_WM_ROLLOUT_LAMBDA": "0.0",
            "ARC_WM_LR": "0.001",
        }
    ):
        model = lewm.LeWorldModel(grid=grid_size, device=device, seed=seed)

    if not model.ok:
        raise RuntimeError("LeWorldModel failed to initialize")

    for _ in range(60):
        y, x = int(rng.integers(0, hi + 1)), int(rng.integers(0, hi + 1))
        g = _make_grid(np, grid_size, y, x)
        model.observe(g, "RESET", g)
        for _ in range(20):
            a = actions[int(rng.integers(0, len(actions)))]
            ny, nx = _step_pos(y, x, a, _RULE_PRE, grid_size)
            ng = _make_grid(np, grid_size, ny, nx)
            model.observe(g, a, ng)
            y, x, g = ny, nx, ng

    for _ in range(pretrain_steps):
        model.train_step()

    for p in model.encoder.parameters():
        p.requires_grad_(False)
    model.freeze_encoder = True
    model.pred_ce_lambda = 0.0
    pred_params = list(model.predictor.parameters())
    if getattr(model, "game_emb", None) is not None:
        pred_params += list(model.game_emb.parameters())
    model._opt = torch.optim.Adam(pred_params, lr=model.lr)

    settle_steps = min(10, max(5, pretrain_steps // 20))
    for _ in range(settle_steps):
        model.train_step()

    ctl = online_lr_cls(model, enabled=True)
    cal_mses: List[float] = []
    for _ in range(20):
        m = model.train_step()
        if m is not None:
            ctl.after_step(m)
            if "mse" in m:
                cal_mses.append(float(m["mse"]))
    ctl.restore()
    if cal_mses:
        ctl._mse_ema = sum(cal_mses) / len(cal_mses)

    start_y, start_x = grid_size // 3, grid_size // 3
    pre_walk = _non_clamped_walk(rng, start_y, start_x, t_mut, _RULE_PRE, grid_size)
    trace: List[Dict[str, Any]] = []
    episode_steps: List[Dict[str, Any]] = []

    last_y, last_x = start_y, start_x
    for t, (y, x, a, ny, nx) in enumerate(pre_walk):
        g = _make_grid(np, grid_size, y, x)
        ng = _make_grid(np, grid_size, ny, nx)
        z_t = model.encode(g)
        z_pred = model.predict(z_t, a)
        z_next = model.encode(ng)
        surp = float(((z_pred - z_next) ** 2).sum().item())
        pred_obs = model.decode(z_pred)
        acc = _cell_accuracy(np, pred_obs, ng)
        cur_lr = float(model._opt.param_groups[0]["lr"])
        trace.append(
            {
                "t": t,
                "action": a,
                "mutation": False,
                "surprise": surp,
                "frozen_surprise": surp,
                "cell_acc": acc,
                "cell_err": 1.0 - acc,
                "frozen_cell_acc": acc,
                "frozen_cell_err": 1.0 - acc,
                "lr": cur_lr,
                "lr_factor": 1.0,
            }
        )
        episode_steps.append(
            {
                "t": t,
                "obs": g,
                "action": a,
                "next_obs": ng,
                "reward": 0.0,
                "done": False,
                "z_t": z_t.detach().cpu().tolist(),
                "z_pred": z_pred.detach().cpu().tolist(),
                "z_dream": z_pred.detach().cpu().tolist(),
                "pred_obs": pred_obs,
                "dream_obs": pred_obs,
                "surprise": surp,
                "lr": cur_lr,
                "mutation": False,
            }
        )
        last_y, last_x = ny, nx

    snap = _snapshot_model(model, ctl)

    post_walk = _non_clamped_walk(rng, last_y, last_x, k_adapt, _RULE_POST, grid_size)
    eval_walk = _non_clamped_walk(
        rng, max(2, grid_size // 4), max(2, grid_size // 4), eval_steps, _RULE_POST, grid_size
    )

    _restore_model(model, ctl, snap)
    frozen_post_trace: List[Dict[str, float]] = []
    for y, x, a, ny, nx in post_walk:
        g = _make_grid(np, grid_size, y, x)
        ng = _make_grid(np, grid_size, ny, nx)
        z_t = model.encode(g)
        z_pred = model.predict(z_t, a)
        z_next = model.encode(ng)
        surp = float(((z_pred - z_next) ** 2).sum().item())
        acc = _cell_accuracy(np, model.decode(z_pred), ng)
        frozen_post_trace.append({"surprise": surp, "cell_acc": acc})

    frozen_eval_surp: List[float] = []
    frozen_eval_acc: List[float] = []
    for y, x, a, ny, nx in eval_walk:
        g = _make_grid(np, grid_size, y, x)
        ng = _make_grid(np, grid_size, ny, nx)
        z_t = model.encode(g)
        z_pred = model.predict(z_t, a)
        z_next = model.encode(ng)
        frozen_eval_surp.append(float(((z_pred - z_next) ** 2).sum().item()))
        frozen_eval_acc.append(_cell_accuracy(np, model.decode(z_pred), ng))

    _restore_model(model, ctl, snap)
    model._buf.clear()
    model._reindex_succ()
    model.batch = 16
    model.inv_lambda = 0.0

    for idx, (y, x, a, ny, nx) in enumerate(post_walk):
        t = t_mut + idx
        g = _make_grid(np, grid_size, y, x)
        ng = _make_grid(np, grid_size, ny, nx)

        z_t = model.encode(g)
        z_pred = model.predict(z_t, a)
        z_next = model.encode(ng)
        surp = float(((z_pred - z_next) ** 2).sum().item())
        pred_obs = model.decode(z_pred)
        acc = _cell_accuracy(np, pred_obs, ng)

        model.observe(g, a, ng)
        if len(model._buf) > 48:
            del model._buf[:-48]
            model._reindex_succ()
        cur_lr = float(model._opt.param_groups[0]["lr"])
        lr_factor = cur_lr / max(float(snap["lr"]), 1e-12)
        if len(model._buf) >= 8:
            for _ in range(5):
                m = model.train_step()
                if m is not None:
                    applied = ctl.after_step(m)
                    if applied is not None:
                        cur_lr = float(applied["lr"])
                        lr_factor = float(applied["lr_factor"])

        frz = frozen_post_trace[idx]
        trace.append(
            {
                "t": t,
                "action": a,
                "mutation": bool(idx == 0),
                "surprise": surp,
                "frozen_surprise": frz["surprise"],
                "cell_acc": acc,
                "cell_err": 1.0 - acc,
                "frozen_cell_acc": frz["cell_acc"],
                "frozen_cell_err": 1.0 - frz["cell_acc"],
                "lr": cur_lr,
                "lr_factor": lr_factor,
            }
        )
        episode_steps.append(
            {
                "t": t,
                "obs": g,
                "action": a,
                "next_obs": ng,
                "reward": 0.0,
                "done": False,
                "z_t": z_t.detach().cpu().tolist(),
                "z_pred": z_pred.detach().cpu().tolist(),
                "z_dream": z_pred.detach().cpu().tolist(),
                "pred_obs": pred_obs,
                "dream_obs": pred_obs,
                "surprise": surp,
                "lr": cur_lr,
                "mutation": bool(idx == 0),
            }
        )

    ttt_eval_surp: List[float] = []
    ttt_eval_acc: List[float] = []
    for y, x, a, ny, nx in eval_walk:
        g = _make_grid(np, grid_size, y, x)
        ng = _make_grid(np, grid_size, ny, nx)
        z_t = model.encode(g)
        z_pred = model.predict(z_t, a)
        z_next = model.encode(ng)
        ttt_eval_surp.append(float(((z_pred - z_next) ** 2).sum().item()))
        ttt_eval_acc.append(_cell_accuracy(np, model.decode(z_pred), ng))

    voe_metrics = compute_voe_summary(
        trace,
        t_mut,
        frozen_post_surprise=sum(frozen_eval_surp) / len(frozen_eval_surp),
        frozen_post_cell_acc=sum(frozen_eval_acc) / len(frozen_eval_acc),
        post_ttt_eval_surprise=sum(ttt_eval_surp) / len(ttt_eval_surp),
        post_ttt_eval_cell_acc=sum(ttt_eval_acc) / len(ttt_eval_acc),
    )

    episode = {
        "episode_id": f"voe_counterfactual_seed{seed}",
        "world": "voe_rule_mutation_grid16",
        "condition": "ttt_online_lr_vs_frozen",
        "seed": int(seed),
        "steps": episode_steps,
        "voe_trace": trace,
        "voe_metrics": voe_metrics,
        "metrics": {
            "solved": bool(voe_metrics["ttt_beats_frozen"]),
            "actions_taken": int(len(episode_steps)),
            "human_baseline": int(len(episode_steps)),
            "rhae": 1.0,
            "cloud_cost_usd": 0.0,
        },
    }

    return {
        "world": "voe_rule_mutation_grid16",
        "seed": int(seed),
        "device": device,
        "voe_metrics": voe_metrics,
        "voe_trace": trace,
        "episodes": [episode],
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="awpredict.voe",
        description="Run Violation-of-Expectation counterfactual spike->collapse benchmark",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pretrain-steps", type=int, default=1000)
    ap.add_argument("--t-mut", type=int, default=10)
    ap.add_argument("--k-adapt", type=int, default=48)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", help="optional JSON output path")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        res = run_voe_counterfactual(
            seed=args.seed,
            pretrain_steps=args.pretrain_steps,
            t_mut=args.t_mut,
            k_adapt=args.k_adapt,
            device=args.device,
        )
    except Exception as exc:
        print(f"voe error: {exc}", file=sys.stderr)
        return 2

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")

    m = res["voe_metrics"]
    if args.json or not args.out:
        print(json.dumps(m, indent=2))
    else:
        print(
            f"voe: pre={m['pre_mut_surprise']:.3f} spike={m['spike_surprise']:.3f} "
            f"(x{m['spike_ratio']:.2f}) -> post_ttt={m['post_ttt_surprise']:.3f} "
            f"(collapse={m['collapse_ratio']:.2f}, k={m['recovery_steps_k']}) vs "
            f"frozen={m['frozen_post_surprise']:.3f} | "
            f"acc ttt={m['post_ttt_cell_acc']:.4f} vs frozen={m['frozen_post_cell_acc']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
