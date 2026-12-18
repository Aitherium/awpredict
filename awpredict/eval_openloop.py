"""Stratified multi-step open-loop rollout evaluation vs copy-last & lookup.

Evaluates a world model across rollout horizons H in (1, 5, 10, 20) over three
mutually exclusive generalization buckets:
  1. seen_sa: exact (state, action) transitions observed during training
  2. unseen_sa: known object/rule family with novel (state, action) pairs
  3. unseen_composition: novel multi-object combinations never seen together

Supports two real modes:
  * run_synthetic_openloop_eval(...) -- self-contained compositional multi-object
    16x16 grid suite that trains and evaluates a compact spatial LeWorldModel.
  * eval_checkpoint_openloop(ckpt_path, ...) -- loads a real LeWorldModel
    checkpoint (e.g., 134,576-step ARC-AGI-3 lewm.ckpt) and runs a causal 80/20
    temporal split over buffered episode chains (or .recording.jsonl files).

Torch and numpy are imported lazily so CLI/package imports remain lightweight.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

HORIZONS: Tuple[int, ...] = (1, 5, 10, 20)
BUCKETS: Tuple[str, ...] = ("seen_sa", "unseen_sa", "unseen_composition")

_BG = 5
_MOVES: Dict[str, Tuple[int, int]] = {
    "ACTION1": (-1, 0),
    "ACTION2": (1, 0),
    "ACTION3": (0, -1),
    "ACTION4": (0, 1),
}
_OPPOSITE: Dict[str, str] = {
    "ACTION1": "ACTION2",
    "ACTION2": "ACTION1",
    "ACTION3": "ACTION4",
    "ACTION4": "ACTION3",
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


@contextlib.contextmanager
def _scoped_rng(seed: int, torch_mod: Any) -> Iterator[None]:
    py_state = random.getstate()
    try:
        import numpy as np_mod

        np_state = np_mod.random.get_state()
    except Exception:
        np_mod = None
        np_state = None
    torch_state = torch_mod.get_rng_state()
    cuda_ok = bool(torch_mod.cuda.is_available())
    cuda_states = torch_mod.cuda.get_rng_state_all() if cuda_ok else None
    cudnn = getattr(torch_mod.backends, "cudnn", None)
    old_det = getattr(cudnn, "deterministic", None) if cudnn is not None else None
    old_bench = getattr(cudnn, "benchmark", None) if cudnn is not None else None
    try:
        random.seed(int(seed))
        if np_mod is not None:
            np_mod.random.seed(int(seed) & 0xFFFFFFFF)
        torch_mod.manual_seed(int(seed))
        if cuda_ok:
            torch_mod.cuda.manual_seed_all(int(seed))
        if cudnn is not None:
            cudnn.deterministic = True
            cudnn.benchmark = False
        yield
    finally:
        random.setstate(py_state)
        if np_mod is not None and np_state is not None:
            np_mod.random.set_state(np_state)
        torch_mod.set_rng_state(torch_state)
        if cuda_ok and cuda_states is not None:
            torch_mod.cuda.set_rng_state_all(cuda_states)
        if cudnn is not None and old_det is not None and old_bench is not None:
            cudnn.deterministic = old_det
            cudnn.benchmark = old_bench


def _copy_grid(grid: Any) -> Any:
    if hasattr(grid, "tolist"):
        return grid.tolist()
    return copy.deepcopy(grid)


def hash_grid(grid: Any) -> str:
    """Deterministic content hash for a 2D grid or observation."""
    if hasattr(grid, "detach"):
        grid = grid.detach().cpu().tolist()
    elif hasattr(grid, "tolist"):
        grid = grid.tolist()
    h = hashlib.sha256()
    if isinstance(grid, (list, tuple)) and grid and isinstance(grid[0], (list, tuple)):
        rows = len(grid)
        cols = len(grid[0])
        h.update(f"{rows}x{cols}:".encode("ascii"))
        flat = bytes(int(c) & 0xFF for r in grid for c in r)
        h.update(flat)
    else:
        h.update(json.dumps(grid, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def action_key(action: Any) -> str:
    """Canonical string key for an ARC / grid action."""
    if isinstance(action, dict):
        aid = action.get("name", action.get("id"))
        base = action_key(aid)
        if action.get("x") is not None and action.get("y") is not None:
            return f"{base}({int(action['x'])},{int(action['y'])})"
        return base
    if isinstance(action, (tuple, list)) and action:
        base = action_key(action[0])
        if len(action) >= 3:
            return f"{base}({int(action[1])},{int(action[2])})"
        return base
    if isinstance(action, int):
        return "RESET" if action == 0 else f"ACTION{action}"
    s = str(action).strip().upper().replace(" ", "")
    if s.isdigit():
        n = int(s)
        return "RESET" if n == 0 else f"ACTION{n}"
    return s


def composition_signature(grid: Any) -> Tuple[int, ...]:
    """Sorted tuple of distinct non-background color IDs present in a 2D grid."""
    if hasattr(grid, "detach"):
        grid = grid.detach().cpu().tolist()
    elif hasattr(grid, "tolist"):
        grid = grid.tolist()
    counts: Dict[int, int] = {}
    for row in grid:
        for cell in row:
            c = int(cell)
            counts[c] = counts.get(c, 0) + 1
    if not counts:
        return ()
    bg = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return tuple(sorted(c for c in counts if c != bg))


class TabularLookupBaseline:
    """Causal exact (state_hash, action) lookup built strictly from training data.

    On an exact training (state_hash, action) hit, returns the observed next
    grid; on any miss, falls back to copy-last (predicts state stays unchanged).
    """

    def __init__(self) -> None:
        self._table: Dict[Tuple[str, str], Any] = {}
        self.seen_states: set[str] = set()
        self.seen_pairs: set[Tuple[str, str]] = set()
        self.n_transitions: int = 0

    def fit(self, transitions: Iterable[Tuple[Any, Any, Any]]) -> "TabularLookupBaseline":
        for obs, action, next_obs in transitions:
            sh = hash_grid(obs)
            ak = action_key(action)
            self.seen_states.add(sh)
            self.seen_pairs.add((sh, ak))
            self._table[(sh, ak)] = _copy_grid(next_obs)
            self.n_transitions += 1
        return self

    def has_pair(self, grid: Any, action: Any) -> bool:
        return (hash_grid(grid), action_key(action)) in self.seen_pairs

    def predict_step(self, grid: Any, action: Any) -> Tuple[Any, bool]:
        key = (hash_grid(grid), action_key(action))
        nxt = self._table.get(key)
        if nxt is not None:
            return _copy_grid(nxt), True
        return _copy_grid(grid), False

    def rollout(self, seed_grid: Any, actions: Sequence[Any]) -> Tuple[List[Any], int]:
        cur = _copy_grid(seed_grid)
        out: List[Any] = []
        hits = 0
        for act in actions:
            cur, hit = self.predict_step(cur, act)
            if hit:
                hits += 1
            out.append(_copy_grid(cur))
        return out, hits


def classify_window(
    grids: Sequence[Any],
    actions: Sequence[Any],
    train_pairs: set[Tuple[str, str]],
    train_compositions: set[Tuple[int, ...]],
    *,
    explicit_bucket: Optional[str] = None,
) -> str:
    """Assign a trajectory window to one mutually exclusive bucket."""
    if explicit_bucket in BUCKETS:
        return explicit_bucket
    if composition_signature(grids[0]) not in train_compositions:
        return "unseen_composition"
    all_seen = all(
        (hash_grid(grids[i]), action_key(actions[i])) in train_pairs
        for i in range(min(len(actions), len(grids) - 1))
    )
    return "seen_sa" if all_seen else "unseen_sa"


def _cos_sim(np_mod: Any, a: Any, b: Any) -> float:
    na = float(np_mod.linalg.norm(a))
    nb = float(np_mod.linalg.norm(b))
    if na <= 1e-12 and nb <= 1e-12:
        return 1.0
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np_mod.dot(a, b) / (na * nb))


def _grid_acc(np_mod: Any, pred: Any, true: Any) -> float:
    if pred is None or true is None:
        return 0.0
    p = np_mod.asarray(pred, dtype=np_mod.int64)
    t = np_mod.asarray(true, dtype=np_mod.int64)
    if p.shape != t.shape or t.size == 0:
        return 0.0
    return float(np_mod.mean(p == t))


def _to_np(np_mod: Any, z: Any) -> Any:
    if hasattr(z, "detach"):
        return z.detach().cpu().numpy().astype(np_mod.float64).reshape(-1)
    return np_mod.asarray(z, dtype=np_mod.float64).reshape(-1)


def _mean_metrics(rows: List[Dict[str, float]]) -> Dict[str, float]:
    n = len(rows)
    if n == 0:
        return {
            "latent_mse": 0.0,
            "cosine_sim": 0.0,
            "delta_cosine_sim": 0.0,
            "grid_cell_acc": 0.0,
            "grid_cell_err": 1.0,
        }
    keys = ("latent_mse", "cosine_sim", "delta_cosine_sim", "grid_cell_acc", "grid_cell_err")
    return {k: sum(r[k] for r in rows) / n for k in keys}


def evaluate_windows(
    model: Any,
    lookup: TabularLookupBaseline,
    windows: Sequence[Dict[str, Any]],
    *,
    horizons: Sequence[int] = HORIZONS,
    game: Optional[str] = None,
    record_episodes: int = 2,
) -> Dict[str, Any]:
    """Score open-loop rollouts of `model` vs copy_last and tabular_lookup."""
    import numpy as np

    max_h = max(horizons)
    accum: Dict[str, Dict[int, Dict[str, List[Dict[str, float]]]]] = {
        b: {h: {"model": [], "copy_last": [], "tabular_lookup": []} for h in horizons}
        for b in BUCKETS
    }
    lookup_hits: Dict[str, Dict[int, List[float]]] = {b: {h: [] for h in horizons} for b in BUCKETS}
    episodes: List[Dict[str, Any]] = []
    recorded_per_bucket: Dict[str, int] = {b: 0 for b in BUCKETS}

    for w_idx, w in enumerate(windows):
        grids = w["grids"]
        acts = w["actions"]
        bucket = w["bucket"]
        w_game = w.get("game", game)
        if len(grids) < max_h + 1 or len(acts) < max_h:
            continue

        z_true = [_to_np(np, model.encode(g)) for g in grids[: max_h + 1]]
        z0 = model.encode(grids[0])
        z_cur = z0
        z_dream_list: List[Any] = []
        dream_grids: List[Any] = []
        one_step_preds: List[Dict[str, Any]] = []

        for t in range(max_h):
            z_cur = model.predict(z_cur, acts[t], game=w_game)
            z_cur_np = _to_np(np, z_cur)
            z_dream_list.append(z_cur_np)
            dec = model.decode(z_cur) if callable(getattr(model, "decode", None)) else None
            dream_grids.append(dec)

            z_real_t = model.encode(grids[t])
            z_one = model.predict(z_real_t, acts[t], game=w_game)
            z_one_np = _to_np(np, z_one)
            one_dec = model.decode(z_one) if callable(getattr(model, "decode", None)) else None
            surp = float(np.sum((z_one_np - z_true[t + 1]) ** 2))
            one_step_preds.append(
                {
                    "z_one": z_one_np,
                    "pred_obs": one_dec,
                    "surprise": surp,
                }
            )

        lookup_grids, total_hits = lookup.rollout(grids[0], acts[:max_h])
        lookup_z = [_to_np(np, model.encode(g)) for g in lookup_grids]

        for h in horizons:
            idx = h - 1
            zt = z_true[h]
            z0_np = z_true[0]
            dz_true = zt - z0_np
            true_g = grids[h]

            zm = z_dream_list[idx]
            m_acc = _grid_acc(np, dream_grids[idx], true_g)
            accum[bucket][h]["model"].append(
                {
                    "latent_mse": float(np.mean((zm - zt) ** 2)),
                    "cosine_sim": _cos_sim(np, zm, zt),
                    "delta_cosine_sim": _cos_sim(np, zm - z0_np, dz_true),
                    "grid_cell_acc": m_acc,
                    "grid_cell_err": 1.0 - m_acc,
                }
            )

            c_acc = _grid_acc(np, grids[0], true_g)
            accum[bucket][h]["copy_last"].append(
                {
                    "latent_mse": float(np.mean((z0_np - zt) ** 2)),
                    "cosine_sim": _cos_sim(np, z0_np, zt),
                    "delta_cosine_sim": _cos_sim(np, np.zeros_like(z0_np), dz_true),
                    "grid_cell_acc": c_acc,
                    "grid_cell_err": 1.0 - c_acc,
                }
            )

            zl = lookup_z[idx]
            l_acc = _grid_acc(np, lookup_grids[idx], true_g)
            accum[bucket][h]["tabular_lookup"].append(
                {
                    "latent_mse": float(np.mean((zl - zt) ** 2)),
                    "cosine_sim": _cos_sim(np, zl, zt),
                    "delta_cosine_sim": _cos_sim(np, zl - z0_np, dz_true),
                    "grid_cell_acc": l_acc,
                    "grid_cell_err": 1.0 - l_acc,
                }
            )
            lookup_hits[bucket][h].append(total_hits / float(max_h))

        if recorded_per_bucket[bucket] < record_episodes:
            recorded_per_bucket[bucket] += 1
            ep_steps: List[Dict[str, Any]] = []
            for t in range(max_h):
                ep_steps.append(
                    {
                        "t": t,
                        "obs": _copy_grid(grids[t]),
                        "action": action_key(acts[t]),
                        "next_obs": _copy_grid(grids[t + 1]),
                        "reward": 0.0,
                        "done": bool(t == max_h - 1),
                        "z_t": z_true[t].tolist(),
                        "z_pred": one_step_preds[t]["z_one"].tolist(),
                        "z_dream": z_dream_list[t].tolist(),
                        "pred_obs": one_step_preds[t]["pred_obs"],
                        "dream_obs": dream_grids[t],
                        "lookup_obs": lookup_grids[t],
                        "surprise": one_step_preds[t]["surprise"],
                        "lr": float(getattr(model, "lr", 0.0) or 0.0),
                    }
                )
            ep_metrics = {
                "solved": False,
                "actions_taken": int(max_h),
                "human_baseline": int(max_h),
                "rhae": 1.0,
                "cloud_cost_usd": 0.0,
                "bucket": bucket,
            }
            episodes.append(
                {
                    "episode_id": str(w.get("episode_id", f"{bucket}_{w_idx}")),
                    "world": str(w_game or "openloop_grid"),
                    "condition": f"lewm_openloop_{bucket}",
                    "seed": int(w.get("seed", 0)),
                    "bucket": bucket,
                    "steps": ep_steps,
                    "metrics": ep_metrics,
                }
            )

    strata: Dict[str, Dict[str, Any]] = {}
    horizons_summary: Dict[str, Any] = {str(h): {} for h in horizons}

    for b in BUCKETS:
        strata[b] = {}
        for h in horizons:
            m_rows = accum[b][h]["model"]
            c_rows = accum[b][h]["copy_last"]
            l_rows = accum[b][h]["tabular_lookup"]
            n_win = len(m_rows)
            if n_win == 0:
                continue
            m_agg = _mean_metrics(m_rows)
            c_agg = _mean_metrics(c_rows)
            l_agg = _mean_metrics(l_rows)
            entry = {
                "n_windows": n_win,
                "model": m_agg,
                "copy_last": c_agg,
                "tabular_lookup": l_agg,
                "lookup_hit_rate": sum(lookup_hits[b][h]) / n_win,
                "beats_copy_last": bool(m_agg["latent_mse"] < c_agg["latent_mse"]),
                "beats_tabular_lookup": bool(m_agg["latent_mse"] < l_agg["latent_mse"]),
                "beats_copy_last_cell": bool(m_agg["grid_cell_err"] < c_agg["grid_cell_err"]),
                "beats_tabular_lookup_cell": bool(m_agg["grid_cell_err"] < l_agg["grid_cell_err"]),
            }
            strata[b][str(h)] = entry
            horizons_summary[str(h)][b] = entry

    return {
        "horizons": horizons_summary,
        "strata": strata,
        "episodes": episodes,
    }


def _render_scene(
    np_mod: Any,
    grid_size: int,
    moving_pos: Tuple[int, int],
    moving_color: int,
    static_objects: Sequence[Tuple[int, int, int, int]],
) -> List[List[int]]:
    """Render a 16x16 multi-object board: 3x3 moving block + 2x2 static objects."""
    g = np_mod.full((grid_size, grid_size), _BG, dtype=int)
    for sy, sx, sz, sc in static_objects:
        g[sy : sy + sz, sx : sx + sz] = sc
    my, mx = moving_pos
    g[my : my + 3, mx : mx + 3] = moving_color
    return g.tolist()


def _step_block(y: int, x: int, action: str, grid_size: int) -> Tuple[int, int]:
    dy, dx = _MOVES[action]
    hi = grid_size - 3
    return min(max(y + dy, 0), hi), min(max(x + dx, 0), hi)


def _sample_walk(
    rng: Any,
    start_y: int,
    start_x: int,
    length: int,
    grid_size: int,
    forbidden_rects: Sequence[Tuple[int, int, int]] = (),
    avoid_backtrack: bool = False,
) -> Tuple[List[Tuple[int, int]], List[str]]:
    actions = sorted(_MOVES)
    positions: List[Tuple[int, int]] = [(start_y, start_x)]
    acts: List[str] = []
    y, x = start_y, start_x
    prev_act: Optional[str] = None

    def _overlaps(cy: int, cx: int) -> bool:
        for ry, rx, rsz in forbidden_rects:
            if not (cy + 3 <= ry or ry + rsz <= cy or cx + 3 <= rx or rx + rsz <= cx):
                return True
        return False

    for _ in range(length):
        cands = []
        for a in actions:
            if avoid_backtrack and prev_act is not None and a == _OPPOSITE[prev_act]:
                continue
            ny, nx = _step_block(y, x, a, grid_size)
            if (ny, nx) != (y, x) and not _overlaps(ny, nx):
                cands.append((a, ny, nx))
        if not cands:
            for a in actions:
                ny, nx = _step_block(y, x, a, grid_size)
                if (ny, nx) != (y, x) and not _overlaps(ny, nx):
                    cands.append((a, ny, nx))
        if not cands:
            for a in actions:
                ny, nx = _step_block(y, x, a, grid_size)
                if (ny, nx) != (y, x):
                    cands.append((a, ny, nx))
        a, ny, nx = cands[int(rng.integers(0, len(cands)))]
        acts.append(a)
        positions.append((ny, nx))
        y, x = ny, nx
        prev_act = a
    return positions, acts


def run_synthetic_openloop_eval(
    *,
    seed: int = 0,
    grid_size: int = 16,
    train_steps: int = 900,
    horizons: Sequence[int] = HORIZONS,
    device: str = "auto",
    dch: int = 16,
    n_eval_per_bucket: int = 8,
) -> Dict[str, Any]:
    """Self-contained compositional multi-object grid suite across all 3 buckets."""
    import numpy as np
    import torch
    import torch.nn.functional as nn_f

    from .core import lewm

    if not lewm._TORCH_OK:
        raise RuntimeError("torch is required for run_synthetic_openloop_eval")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    max_h = max(horizons)
    world_name = "synthetic_compositional_grid16"

    with _scoped_rng(seed, torch):
        rng = np.random.default_rng(seed)

        unseen_sa_episodes: List[Tuple[List[List[List[int]]], List[str]]] = []
        reserved_pairs: set[Tuple[str, str]] = set()
        for ep_i in range(n_eval_per_bucket):
            sy = 3 + (ep_i % 4) * 2
            sx = 3 + ((ep_i // 2) % 4) * 2
            static_objs = [(1, 1, 2, 11)] if ep_i % 2 == 0 else []
            forb = [(1, 1, 2)] if static_objs else []
            pos, acts = _sample_walk(rng, sy, sx, max_h, grid_size, forb, avoid_backtrack=True)
            grids = [_render_scene(np, grid_size, p, 14, static_objs) for p in pos]
            unseen_sa_episodes.append((grids, acts))
            for t in range(max_h):
                reserved_pairs.add((hash_grid(grids[t]), action_key(acts[t])))

        unseen_comp_episodes: List[Tuple[List[List[List[int]]], List[str]]] = []
        for ep_i in range(n_eval_per_bucket):
            sy = 3 + (ep_i % 3) * 2
            sx = 3 + ((ep_i // 3) % 3) * 2
            if ep_i % 2 == 0:
                static_objs = [(1, 1, 2, 11), (13, 13, 2, 8)]
                mov_col = 14
            else:
                static_objs = [(13, 1, 2, 8)]
                mov_col = 9
            forb = [(y, x, sz) for y, x, sz, _ in static_objs]
            pos, acts = _sample_walk(rng, sy, sx, max_h, grid_size, forb, avoid_backtrack=True)
            grids = [_render_scene(np, grid_size, p, mov_col, static_objs) for p in pos]
            unseen_comp_episodes.append((grids, acts))

        with _scoped_env(
            {
                "ARC_WM_SPATIAL": "1",
                "ARC_WM_DCH": str(dch),
                "ARC_WM_BATCH": "32",
                "ARC_WM_FREEZE_ENCODER": "0",
                "ARC_WM_TARGET_DETACH": "1",
                "ARC_WM_MSE_LAMBDA": "2.0",
                "ARC_WM_PRED_CE_LAMBDA": "1.0",
                "ARC_WM_ROLLOUT_LAMBDA": "1.0",
                "ARC_WM_SIGREG_LAMBDA": "0.25",
                "ARC_WM_SIGREG_M": "64",
                "ARC_WM_INV_LAMBDA": "0.5",
                "ARC_WM_LR": "0.001",
            }
        ):
            model = lewm.LeWorldModel(grid=grid_size, device=device, seed=seed)

        if not model.ok:
            raise RuntimeError("LeWorldModel failed to initialize")

        train_transitions: List[Tuple[Any, str, Any]] = []
        train_episodes: List[Tuple[List[List[List[int]]], List[str]]] = []
        train_compositions: set[Tuple[int, ...]] = set()
        seen_candidates: List[Tuple[List[List[List[int]]], List[str]]] = []

        regimes = [
            (14, []),
            (14, [(1, 1, 2, 11)]),
            (14, [(13, 13, 2, 8)]),
            (9, []),
            (9, [(1, 1, 2, 11)]),
        ]
        hi = grid_size - 3
        for ep_i in range(110):
            mov_col, static_objs = regimes[ep_i % len(regimes)]
            forb = [(y, x, sz) for y, x, sz, _ in static_objs]
            sy = int(rng.integers(0, hi + 1))
            sx = int(rng.integers(0, hi + 1))
            while any(
                not (sy + 3 <= ry or ry + rsz <= sy or sx + 3 <= rx or rx + rsz <= sx)
                for ry, rx, rsz in forb
            ):
                sy = int(rng.integers(0, hi + 1))
                sx = int(rng.integers(0, hi + 1))
            pos, acts = _sample_walk(rng, sy, sx, max_h, grid_size, forb, avoid_backtrack=False)
            grids = [_render_scene(np, grid_size, p, mov_col, static_objs) for p in pos]
            all_non_reserved = all(
                (hash_grid(grids[t]), action_key(acts[t])) not in reserved_pairs
                for t in range(max_h)
            )
            if not all_non_reserved:
                continue
            model.observe(grids[0], "RESET", grids[0], game=world_name)
            for t in range(max_h):
                model.observe(grids[t], acts[t], grids[t + 1], game=world_name)
                train_transitions.append((grids[t], acts[t], grids[t + 1]))
                train_compositions.add(composition_signature(grids[t]))
            train_episodes.append((grids, acts))
            if ep_i % 5 == 0 and len(seen_candidates) < n_eval_per_bucket:
                seen_candidates.append((grids, acts))

        for _ in range(train_steps):
            model.train_step()

        # Multi-step K-step JEPA rollout calibration on frozen encoder (training episodes only)
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        model.freeze_encoder = True
        roll_opt = torch.optim.Adam(model.predictor.parameters(), lr=model.lr * 0.5)
        roll_k = min(10, max_h)
        if train_episodes and roll_k >= 2:
            enc_eps = []
            with torch.no_grad():
                for ep_grids, ep_acts in train_episodes:
                    zs = torch.stack([model.encode(g) for g in ep_grids])
                    ids = torch.stack([model._to_ids(g) for g in ep_grids])
                    a_idx = torch.tensor(
                        [model._parse(a).idx for a in ep_acts],
                        device=model.device,
                        dtype=torch.long,
                    )
                    enc_eps.append((zs, a_idx, ids))
                gctx = (
                    model._game_ctx([world_name] * 24).detach()
                    if getattr(model, "game_emb", None) is not None
                    else None
                )
            cal_steps = max(120, min(250, train_steps // 4))
            for _ in range(cal_steps):
                b_idx = rng.integers(0, len(enc_eps), size=24)
                starts = rng.integers(0, max_h - roll_k + 1, size=24)
                z_cur = torch.stack([enc_eps[int(bi)][0][int(st)] for bi, st in zip(b_idx, starts)])
                loss = torch.zeros((), device=model.device)
                for k in range(roll_k):
                    ak = torch.tensor(
                        [
                            int(enc_eps[int(bi)][1][int(st) + k].item())
                            for bi, st in zip(b_idx, starts)
                        ],
                        device=model.device,
                        dtype=torch.long,
                    )
                    z_cur = model.predictor(
                        model._adapt(z_cur), model._onehot(ak), gctx, coord=None
                    )
                    z_tgt = torch.stack(
                        [enc_eps[int(bi)][0][int(st) + k + 1] for bi, st in zip(b_idx, starts)]
                    )
                    loss = loss + nn_f.mse_loss(z_cur, z_tgt)
                    if k == 0:
                        ids0 = torch.stack(
                            [enc_eps[int(bi)][2][int(st)] for bi, st in zip(b_idx, starts)]
                        )
                        ids1 = torch.stack(
                            [enc_eps[int(bi)][2][int(st) + 1] for bi, st in zip(b_idx, starts)]
                        )
                        w_cell = 1.0 + 100.0 * (ids0 != ids1).float()
                        w_cell = w_cell / w_cell.mean().clamp_min(1e-6)
                        ce_map = nn_f.cross_entropy(model.decoder(z_cur), ids1, reduction="none")
                        loss = loss + 0.25 * (ce_map * w_cell).mean()
                loss = loss / float(roll_k)
                roll_opt.zero_grad()
                loss.backward()
                roll_opt.step()

        lookup = TabularLookupBaseline().fit(train_transitions)
        windows: List[Dict[str, Any]] = []

        for i, (grids, acts) in enumerate(seen_candidates):
            bucket = classify_window(
                grids, acts, lookup.seen_pairs, train_compositions, explicit_bucket="seen_sa"
            )
            windows.append(
                {
                    "episode_id": f"synth_seen_{i}",
                    "grids": grids,
                    "actions": acts,
                    "bucket": bucket,
                    "seed": seed,
                }
            )

        for i, (grids, acts) in enumerate(unseen_sa_episodes):
            bucket = classify_window(
                grids, acts, lookup.seen_pairs, train_compositions, explicit_bucket="unseen_sa"
            )
            windows.append(
                {
                    "episode_id": f"synth_unseen_sa_{i}",
                    "grids": grids,
                    "actions": acts,
                    "bucket": bucket,
                    "seed": seed,
                }
            )

        for i, (grids, acts) in enumerate(unseen_comp_episodes):
            assert composition_signature(grids[0]) not in train_compositions
            bucket = classify_window(
                grids,
                acts,
                lookup.seen_pairs,
                train_compositions,
                explicit_bucket="unseen_composition",
            )
            windows.append(
                {
                    "episode_id": f"synth_unseen_comp_{i}",
                    "grids": grids,
                    "actions": acts,
                    "bucket": bucket,
                    "seed": seed,
                }
            )

        res = evaluate_windows(model, lookup, windows, horizons=horizons, game=world_name)

    def _bucket_passes(b: str) -> bool:
        b_map = res["strata"].get(b, {})
        if not b_map:
            return False
        return all(
            b_map[str(h)]["beats_copy_last"] and b_map[str(h)]["beats_tabular_lookup"]
            for h in horizons
            if str(h) in b_map
        )

    res["mode"] = "synthetic"
    res["world"] = "synthetic_compositional_grid16"
    res["seed"] = int(seed)
    res["device"] = device
    res["train_transitions"] = len(train_transitions)
    res["summary"] = {
        "unseen_sa_beats_all": _bucket_passes("unseen_sa"),
        "unseen_composition_beats_all": _bucket_passes("unseen_composition"),
    }
    for ep in res["episodes"]:
        ep["horizons"] = res["horizons"]
    return res


def _tr_action_str(tr: Any) -> str:
    a = int(tr.a)
    ax = int(getattr(tr, "ax", -1))
    ay = int(getattr(tr, "ay", -1))
    if ax >= 0 and ay >= 0:
        return f"ACTION{a + 1}({ax},{ay})"
    return f"ACTION{a + 1}"


def _extract_buffer_chains(rows: Sequence[Any]) -> List[List[Any]]:
    eps: Dict[Tuple[Optional[str], int], List[Any]] = {}
    for row in rows:
        eps.setdefault((row.game, int(row.ep)), []).append(row)
    chains: List[List[Any]] = []
    for key in sorted(eps, key=lambda k: (str(k[0] or ""), k[1])):
        lst = sorted(eps[key], key=lambda r: int(r.t))
        cur = [lst[0]]
        for r in lst[1:]:
            prev = cur[-1]
            if int(r.t) == int(prev.t) + 1 and bool((prev.ids_tp1 == r.ids_t).all()):
                cur.append(r)
            else:
                chains.append(cur)
                cur = [r]
        chains.append(cur)
    return chains


def _load_recording_chains(paths: Sequence[str]) -> List[Tuple[str, List[Tuple[Any, str, Any]]]]:
    chains: List[Tuple[str, List[Tuple[Any, str, Any]]]] = []
    for p_str in paths:
        p = Path(p_str)
        if not p.is_file():
            continue
        lines = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        game = p.name.split(".")[0]
        cur_chain: List[Tuple[Any, str, Any]] = []
        prev_frame = None
        for row in lines:
            data = row.get("data") or {}
            frame = data.get("frame")
            act = data.get("action_input") or {}
            aid = act.get("id")
            if frame is None:
                continue
            if (
                isinstance(frame, list)
                and frame
                and isinstance(frame[0], list)
                and frame[0]
                and isinstance(frame[0][0], list)
            ):
                frame = frame[-1]
            if aid in (0, None, "RESET"):
                if cur_chain:
                    chains.append((game, cur_chain))
                    cur_chain = []
                prev_frame = frame
                continue
            if prev_frame is not None:
                act_str = action_key(act)
                cur_chain.append((prev_frame, act_str, frame))
            prev_frame = frame
        if cur_chain:
            chains.append((game, cur_chain))
    return chains


def eval_checkpoint_openloop(
    ckpt_path: str,
    *,
    game: Optional[str] = "ls20-9607627b",
    recordings: Optional[Sequence[str]] = None,
    horizons: Sequence[int] = HORIZONS,
    device: str = "auto",
    max_windows: int = 80,
    stride: int = 4,
) -> Dict[str, Any]:
    """Evaluate a trained LeWorldModel checkpoint on a causal 80/20 temporal split."""
    import torch

    from .core import lewm

    if not lewm._TORCH_OK:
        raise RuntimeError("torch is required for eval_checkpoint_openloop")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    with _scoped_env({"ARC_WORLD_ENGINE": "1", "ARC_WM_FREEZE_ENCODER": "1"}):
        model = lewm.LeWorldModel.load(ckpt_path, device=device)

    if not model.ok:
        raise RuntimeError(f"failed to load LeWorldModel checkpoint: {ckpt_path}")

    max_h = max(horizons)
    train_transitions: List[Tuple[Any, str, Any]] = []
    train_compositions: set[Tuple[int, ...]] = set()
    test_chains: List[Tuple[str, List[Tuple[Any, str, Any]]]] = []

    if recordings:
        rec_chains = _load_recording_chains(recordings)
        split_idx = max(1, int(0.8 * len(rec_chains)))
        for g_name, ch in rec_chains[:split_idx]:
            for g0, a, g1 in ch:
                train_transitions.append((g0, a, g1))
                train_compositions.add(composition_signature(g0))
        test_chains = rec_chains[split_idx:]
    else:
        rows = list(getattr(model, "_buf", []))
        if game:
            prefix = game.split("-")[0]
            matched = [r for r in rows if r.game == game]
            if not matched:
                matched = [r for r in rows if r.game and str(r.game).startswith(prefix)]
            rows = matched
        if len(rows) < max_h + 2:
            raise ValueError(f"insufficient buffer transitions ({len(rows)}) for game={game!r}")

        all_chains = _extract_buffer_chains(rows)
        long_chains = [c for c in all_chains if len(c) >= max_h]
        short_chains = [c for c in all_chains if len(c) < max_h]

        if len(long_chains) >= 2:
            n_train_long = max(1, int(round(0.8 * len(long_chains))))
            if n_train_long >= len(long_chains):
                n_train_long = len(long_chains) - 1
            tr_chains = short_chains + long_chains[:n_train_long]
            te_chains = long_chains[n_train_long:]
        else:
            split = int(0.8 * len(rows))
            tr_chains = _extract_buffer_chains(rows[:split])
            te_chains = _extract_buffer_chains(rows[split:])

        for ch in tr_chains:
            for r in ch:
                g0 = r.ids_t.tolist()
                g1 = r.ids_tp1.tolist()
                act = _tr_action_str(r)
                train_transitions.append((g0, act, g1))
                train_compositions.add(composition_signature(g0))

        for ch in te_chains:
            g_name = str(ch[0].game or game or "unknown")
            test_chains.append(
                (g_name, [(r.ids_t.tolist(), _tr_action_str(r), r.ids_tp1.tolist()) for r in ch])
            )

    lookup = TabularLookupBaseline().fit(train_transitions)
    windows: List[Dict[str, Any]] = []
    for c_idx, (g_name, ch) in enumerate(test_chains):
        if len(ch) < max_h:
            continue
        for start in range(0, len(ch) - max_h + 1, max(1, stride)):
            sub = ch[start : start + max_h]
            grids = [sub[0][0]] + [step[2] for step in sub]
            acts = [step[1] for step in sub]
            if composition_signature(grids[0]) not in train_compositions:
                bucket = "unseen_composition"
            elif all(
                (hash_grid(grids[i]), action_key(acts[i])) in lookup.seen_pairs
                for i in range(max_h)
            ):
                bucket = "seen_sa"
            elif (hash_grid(grids[0]), action_key(acts[0])) not in lookup.seen_pairs:
                bucket = "unseen_sa"
            else:
                continue
            windows.append(
                {
                    "episode_id": f"{g_name}_chain{c_idx}_t{start}",
                    "game": g_name,
                    "grids": grids,
                    "actions": acts,
                    "bucket": bucket,
                    "seed": 0,
                }
            )
            if len(windows) >= max_windows:
                break
        if len(windows) >= max_windows:
            break

    if not windows:
        raise ValueError(f"no contiguous H={max_h} held-out windows found for game={game!r}")

    res = evaluate_windows(model, lookup, windows, horizons=horizons, game=game, record_episodes=1)

    unseen_summary: Dict[str, bool] = {}
    for b in ("unseen_sa", "unseen_composition"):
        b_map = res["strata"].get(b, {})
        if b_map:
            unseen_summary[f"{b}_beats_all"] = all(
                b_map[str(h)]["beats_copy_last"] and b_map[str(h)]["beats_tabular_lookup"]
                for h in horizons
                if str(h) in b_map
            )

    res["mode"] = "checkpoint"
    res["ckpt"] = str(ckpt_path)
    res["world"] = str(game or "all")
    res["device"] = device
    res["train_transitions"] = len(train_transitions)
    res["n_windows_total"] = len(windows)
    res["summary"] = unseen_summary
    for ep in res["episodes"]:
        ep["horizons"] = res["horizons"]
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="awpredict.eval_openloop",
        description="Stratified open-loop rollout evaluation vs copy-last & tabular lookup",
    )
    ap.add_argument("--ckpt", help="path to trained lewm.ckpt (uses synthetic suite if omitted)")
    ap.add_argument("--game", default="ls20-9607627b", help="game prefix/id for --ckpt mode")
    ap.add_argument("--recordings", nargs="*", help="optional .recording.jsonl paths")
    ap.add_argument("--horizons", default="1,5,10,20", help="comma-separated horizons")
    ap.add_argument(
        "--train-steps", type=int, default=900, help="training steps for synthetic mode"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", help="optional JSON output path")
    ap.add_argument("--json", action="store_true", help="print compact horizon summary JSON")
    args = ap.parse_args(argv)

    horizons = tuple(int(x.strip()) for x in args.horizons.split(",") if x.strip())

    try:
        if args.ckpt:
            res = eval_checkpoint_openloop(
                args.ckpt,
                game=args.game,
                recordings=args.recordings,
                horizons=horizons,
                device=args.device,
            )
        else:
            res = run_synthetic_openloop_eval(
                seed=args.seed,
                train_steps=args.train_steps,
                horizons=horizons,
                device=args.device,
            )
    except Exception as exc:
        print(f"eval_openloop error: {exc}", file=sys.stderr)
        return 2

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")

    compact = {
        "mode": res["mode"],
        "world": res["world"],
        "train_transitions": res["train_transitions"],
        "summary": res["summary"],
        "strata": res["strata"],
    }
    if args.json or not args.out:
        print(json.dumps(compact, indent=2))
    else:
        for b, h_map in res["strata"].items():
            for h_str, row in h_map.items():
                print(
                    f"[{b} H={h_str} n={row['n_windows']}] "
                    f"mse={row['model']['latent_mse']:.5f} "
                    f"(copy={row['copy_last']['latent_mse']:.5f}, "
                    f"lookup={row['tabular_lookup']['latent_mse']:.5f}) "
                    f"acc={row['model']['grid_cell_acc']:.4f}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
