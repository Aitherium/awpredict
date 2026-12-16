"""Clean-room Platonic SVD Procrustes bridge & static vs. tangent ablation.

Tests whether aligning two independent representation spaces over tangent
displacements (delta_z = z_{t+tau} - z_t) yields stronger cross-space retrieval
than aligning static states (z_t) alone, using a single closed-form orthogonal
Procrustes SVD solver with episode-level train/holdout splits and derangement
shuffled-pair chance controls.

Pure numpy (optional at import time); never imports torch or external codebases.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
    _NP_OK = True
except ImportError:  # pragma: no cover - numpy ships with the dev extra
    np = None  # type: ignore[assignment]
    _NP_OK = False

_ORTHO_TOL = 1e-6


class PlatonicUnavailableError(RuntimeError):
    """Raised when numpy is missing and Platonic SVD cannot run."""


def _need_numpy() -> Any:
    if not _NP_OK:
        raise PlatonicUnavailableError("numpy is required for platonic_svd")
    return np


def _as_2d_float(arr: Any, name: str) -> "np.ndarray":
    _need_numpy()
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 2 or a.shape[1] < 1:
        raise ValueError(f"{name} must be a 2D array with >=2 rows, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return a


def _unit_rows(x: "np.ndarray") -> "np.ndarray":
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    out = x / safe
    zero_mask = (norms[:, 0] <= 1e-12)
    if np.any(zero_mask):
        out[zero_mask] = 0.0
    return out


def _derangement(n: int, rng: "np.random.Generator") -> "np.ndarray":
    if n < 2:
        raise ValueError("derangement requires n >= 2")
    order = rng.permutation(n)
    perm = np.empty(n, dtype=np.int64)
    perm[order] = np.roll(order, -1)
    return perm


@dataclass(frozen=True)
class ProcrustesBridge:
    """Closed-form centered orthogonal Procrustes + scalar scale map."""

    M: Any
    src_mean: Any
    dst_mean: Any
    scale: float
    n_pairs: int
    orthonormal_err: float

    def apply(self, vecs: Any, normalize: bool = False) -> "np.ndarray":
        _need_numpy()
        arr = np.asarray(vecs, dtype=np.float64)
        single = arr.ndim == 1
        mat = arr[None, :] if single else arr
        if mat.ndim != 2 or mat.shape[1] != self.src_mean.shape[0]:
            raise ValueError(
                f"expected shape (*, {self.src_mean.shape[0]}), got {arr.shape}"
            )
        mapped = (mat - self.src_mean) @ self.M * self.scale + self.dst_mean
        if normalize:
            mapped = _unit_rows(mapped)
        return mapped[0] if single else mapped

    def to_dict(self) -> Dict[str, Any]:
        return {
            "src_dim": int(self.src_mean.shape[0]),
            "dst_dim": int(self.dst_mean.shape[0]),
            "scale": float(self.scale),
            "n_pairs": int(self.n_pairs),
            "orthonormal_err": float(self.orthonormal_err),
        }


def _orthonormal_error(mat: "np.ndarray") -> float:
    d_src, d_dst = mat.shape
    if d_src <= d_dst:
        gram = mat @ mat.T
        eye = np.eye(d_src, dtype=np.float64)
    else:
        gram = mat.T @ mat
        eye = np.eye(d_dst, dtype=np.float64)
    return float(np.max(np.abs(gram - eye)))


def fit_procrustes(x_src: Any, y_dst: Any) -> ProcrustesBridge:
    """Fit a single-SVD centered orthogonal Procrustes bridge x_src -> y_dst."""
    x = _as_2d_float(x_src, "x_src")
    y = _as_2d_float(y_dst, "y_dst")
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            f"row count mismatch: x_src has {x.shape[0]}, y_dst has {y.shape[0]}"
        )
    src_mean = x.mean(axis=0)
    dst_mean = y.mean(axis=0)
    xc = x - src_mean
    yc = y - dst_mean

    d_src, d_dst = x.shape[1], y.shape[1]
    if d_src <= d_dst:
        u, _, vt = np.linalg.svd(xc.T @ yc, full_matrices=False)
        M = u @ vt
    else:
        u, _, vt = np.linalg.svd(yc.T @ xc, full_matrices=False)
        M = (u @ vt).T

    ortho_err = _orthonormal_error(M)
    if ortho_err > _ORTHO_TOL:
        raise ValueError(f"Procrustes matrix failed orthonormality check: {ortho_err:.3e}")

    rot = xc @ M
    denom = float(np.sum(rot * rot))
    scale = float(np.sum(rot * yc) / denom) if denom > 1e-12 else 1.0
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0

    return ProcrustesBridge(
        M=M,
        src_mean=src_mean,
        dst_mean=dst_mean,
        scale=scale,
        n_pairs=int(x.shape[0]),
        orthonormal_err=ortho_err,
    )


def _retrieval_metrics(
    pred_unit: "np.ndarray",
    target_unit: "np.ndarray",
    top_k: Sequence[int],
    chunk_size: int = 512,
) -> Dict[str, Any]:
    n = int(pred_unit.shape[0])
    ks = sorted({int(k) for k in top_k if int(k) >= 1})
    if 1 not in ks:
        ks = [1] + ks
    hits = {k: 0 for k in ks}
    cos_sum = 0.0

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim = pred_unit[start:end] @ target_unit.T
        row_idx = np.arange(start, end)
        true_scores = sim[np.arange(end - start), row_idx]
        cos_sum += float(np.sum(true_scores))
        n_ge_excl_self = np.maximum(
            0, np.sum(sim >= (true_scores[:, None] - 1e-12), axis=1) - 1
        )
        for k in ks:
            hits[k] += int(np.sum(n_ge_excl_self < k))

    out: Dict[str, Any] = {
        "pool_size": n,
        "mean_cosine": cos_sum / n,
    }
    for k in ks:
        out[f"top{k}"] = hits[k] / n
    return out


def evaluate_bridge(
    bridge: ProcrustesBridge,
    x_holdout: Any,
    y_holdout: Any,
    *,
    seed: int = 0,
    top_k: Sequence[int] = (1, 5),
    x_train: Any = None,
    y_train: Any = None,
) -> Dict[str, Any]:
    """Score a ProcrustesBridge on held-out pairs + derangement chance control."""
    x = _as_2d_float(x_holdout, "x_holdout")
    y = _as_2d_float(y_holdout, "y_holdout")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x_holdout and y_holdout must have the same number of rows")

    pred = bridge.apply(x, normalize=False)
    pn = _unit_rows(pred)
    yn = _unit_rows(y)

    aligned = _retrieval_metrics(pn, yn, top_k=top_k)

    rng = np.random.default_rng(seed)
    perm = _derangement(y.shape[0], rng)
    shuffled = _retrieval_metrics(pn, yn[perm], top_k=top_k)

    result: Dict[str, Any] = {
        "pool_size": aligned["pool_size"],
        "mean_cosine": aligned["mean_cosine"],
        "orthonormal_err": bridge.orthonormal_err,
        "scale": bridge.scale,
        "shuffled_mean_cosine": shuffled["mean_cosine"],
    }
    for k in sorted({int(v) for v in top_k if int(v) >= 1} | {1}):
        result[f"top{k}"] = aligned[f"top{k}"]
        result[f"shuffled_top{k}"] = shuffled[f"top{k}"]

    if x_train is not None and y_train is not None:
        xt = _as_2d_float(x_train, "x_train")
        yt = _as_2d_float(y_train, "y_train")
        if xt.shape[0] == yt.shape[0] and xt.shape[0] >= 2:
            tr_perm = _derangement(yt.shape[0], np.random.default_rng(seed + 101))
            shuf_bridge = fit_procrustes(xt, yt[tr_perm])
            shuf_pn = _unit_rows(shuf_bridge.apply(x, normalize=False))
            shuf_fit = _retrieval_metrics(shuf_pn, yn, top_k=top_k)
            result["shuffled_fit_top1"] = shuf_fit["top1"]
            result["shuffled_fit_mean_cosine"] = shuf_fit["mean_cosine"]

    return result


def default_grid_view(step: Dict[str, Any]) -> "np.ndarray":
    """Independent deterministic perceptual/spatial descriptor from grid obs."""
    _need_numpy()
    obs = step.get("obs")
    if obs is None:
        raise ValueError("step has no 'obs' field for default_grid_view")
    arr = np.asarray(obs, dtype=np.float64)
    if arr.ndim == 1:
        return arr.astype(np.float64)
    if arr.ndim != 2:
        arr = arr.reshape(arr.shape[0], -1)
    h, w = arr.shape
    n_cells = float(max(h * w, 1))
    ids = np.clip(np.rint(arr).astype(np.int64), 0, 15)
    counts = np.bincount(ids.reshape(-1), minlength=16).astype(np.float64)
    bg = int(np.argmax(counts))
    fg_mask = (ids != bg)

    ys, xs = np.indices((h, w), dtype=np.float64)
    yn = ys / max(h - 1, 1)
    xn = xs / max(w - 1, 1)
    feats: List[float] = []
    feats.extend((counts / n_cells).tolist())
    for c in range(16):
        mask = (ids == c) & (c != bg)
        cnt = float(np.sum(mask))
        if cnt > 0:
            feats.append(float(np.mean(yn[mask])))
            feats.append(float(np.mean(xn[mask])))
        else:
            feats.extend([0.0, 0.0])

    hm, wm = h // 2, w // 2
    quads = (
        fg_mask[:hm, :wm],
        fg_mask[:hm, wm:],
        fg_mask[hm:, :wm],
        fg_mask[hm:, wm:],
    )
    for q in quads:
        feats.append(float(np.mean(q)) if q.size else 0.0)

    if np.any(fg_mask):
        feats.append(float(np.mean(yn[fg_mask])))
        feats.append(float(np.mean(xn[fg_mask])))
        feats.append(float(np.std(yn[fg_mask])))
        feats.append(float(np.std(xn[fg_mask])))
    else:
        feats.extend([0.5, 0.5, 0.0, 0.0])

    return np.asarray(feats, dtype=np.float64)


def extract_trajectory_pairs(
    trajectories: Sequence[Dict[str, Any]],
    *,
    tau: int = 1,
    view_fn: Optional[Callable[[Dict[str, Any]], Any]] = None,
) -> Dict[str, Any]:
    """Extract aligned static (z_t, y_t) and tangent (z_{t+tau}-z_t, y_{t+tau}-y_t)
    pairs strictly within episode boundaries.
    """
    _need_numpy()
    if tau < 1:
        raise ValueError(f"tau must be >= 1, got {tau}")

    xs_stat: List["np.ndarray"] = []
    ys_stat: List["np.ndarray"] = []
    xs_tang: List["np.ndarray"] = []
    ys_tang: List["np.ndarray"] = []
    ep_ids: List[str] = []

    for ep_idx, ep in enumerate(trajectories):
        ep_id = str(ep.get("episode_id", f"ep_{ep_idx}"))
        steps = ep.get("steps") or []
        if len(steps) <= tau:
            continue

        z_seq: List[Optional["np.ndarray"]] = []
        y_seq: List[Optional["np.ndarray"]] = []
        for s in steps:
            z_raw = s.get("z_t")
            z_vec = (
                np.asarray(z_raw, dtype=np.float64).reshape(-1)
                if z_raw is not None
                else None
            )
            z_seq.append(z_vec)

            if view_fn is not None:
                y_raw = view_fn(s)
            elif "y_t" in s and s["y_t"] is not None:
                y_raw = s["y_t"]
            elif "z_alt" in s and s["z_alt"] is not None:
                y_raw = s["z_alt"]
            elif s.get("obs") is not None:
                y_raw = default_grid_view(s)
            else:
                y_raw = None
            y_vec = (
                np.asarray(y_raw, dtype=np.float64).reshape(-1)
                if y_raw is not None
                else None
            )
            y_seq.append(y_vec)

        for i in range(len(steps) - tau):
            j = i + tau
            ti = steps[i].get("t")
            tj = steps[j].get("t")
            if isinstance(ti, int) and isinstance(tj, int) and (tj - ti) != tau:
                continue
            z0, z1 = z_seq[i], z_seq[j]
            y0, y1 = y_seq[i], y_seq[j]
            if z0 is None or z1 is None or y0 is None or y1 is None:
                continue
            if z0.shape != z1.shape or y0.shape != y1.shape:
                continue
            dz = z1 - z0
            dy = y1 - y0
            if not (np.all(np.isfinite(z0)) and np.all(np.isfinite(y0))):
                continue
            if float(np.linalg.norm(dz)) <= 1e-12 or float(np.linalg.norm(dy)) <= 1e-12:
                continue
            xs_stat.append(z0)
            ys_stat.append(y0)
            xs_tang.append(dz)
            ys_tang.append(dy)
            ep_ids.append(ep_id)

    if len(xs_stat) < 4:
        raise ValueError(
            f"need at least 4 valid non-zero-tangent pairs (got {len(xs_stat)})"
        )

    return {
        "x_static": np.stack(xs_stat),
        "y_static": np.stack(ys_stat),
        "x_tangent": np.stack(xs_tang),
        "y_tangent": np.stack(ys_tang),
        "episode_ids": ep_ids,
        "tau": int(tau),
    }


def _split_indices(
    n: int,
    episode_ids: Optional[Sequence[str]],
    holdout_frac: float,
    seed: int,
) -> Tuple["np.ndarray", "np.ndarray", str]:
    rng = np.random.default_rng(seed)
    if episode_ids is not None:
        if len(episode_ids) != n:
            raise ValueError("episode_ids length must match number of pairs")
        unique_eps = sorted({str(e) for e in episode_ids})
        if len(unique_eps) >= 2:
            perm_eps = rng.permutation(len(unique_eps))
            n_hold_eps = max(1, min(len(unique_eps) - 1, int(round(len(unique_eps) * holdout_frac))))
            hold_set = {unique_eps[int(idx)] for idx in perm_eps[:n_hold_eps]}
            hold_idx = np.array([i for i, e in enumerate(episode_ids) if str(e) in hold_set], dtype=np.int64)
            train_idx = np.array([i for i, e in enumerate(episode_ids) if str(e) not in hold_set], dtype=np.int64)
            if len(train_idx) >= 2 and len(hold_idx) >= 2:
                return train_idx, hold_idx, "episode"

    perm = rng.permutation(n)
    n_hold = max(2, min(n - 2, int(round(n * holdout_frac))))
    mode = "random_fallback" if episode_ids is not None else "random"
    return perm[n_hold:], perm[:n_hold], mode


def ablate_static_vs_tangent(
    x_static: Any,
    y_static: Any,
    x_tangent: Any,
    y_tangent: Any,
    *,
    episode_ids: Optional[Sequence[str]] = None,
    holdout_frac: float = 0.25,
    seed: int = 0,
    tau: int = 1,
    top_k: Sequence[int] = (1, 5),
) -> Dict[str, Any]:
    """Compare static z_t vs tangent (z_{t+tau}-z_t) Procrustes alignment on a
    leak-free episode-level holdout split, with derangement chance controls.
    """
    xs = _as_2d_float(x_static, "x_static")
    ys = _as_2d_float(y_static, "y_static")
    xt = _as_2d_float(x_tangent, "x_tangent")
    yt = _as_2d_float(y_tangent, "y_tangent")
    n = xs.shape[0]
    if not (ys.shape[0] == xt.shape[0] == yt.shape[0] == n):
        raise ValueError("all four arrays must share the same row count")

    train_idx, hold_idx, split_mode = _split_indices(n, episode_ids, holdout_frac, seed)

    b_static = fit_procrustes(xs[train_idx], ys[train_idx])
    res_static = evaluate_bridge(
        b_static,
        xs[hold_idx],
        ys[hold_idx],
        seed=seed,
        top_k=top_k,
        x_train=xs[train_idx],
        y_train=ys[train_idx],
    )

    b_tangent = fit_procrustes(xt[train_idx], yt[train_idx])
    res_tangent = evaluate_bridge(
        b_tangent,
        xt[hold_idx],
        yt[hold_idx],
        seed=seed,
        top_k=top_k,
        x_train=xt[train_idx],
        y_train=yt[train_idx],
    )

    chance_ceiling = max(0.15, 5.0 / max(int(hold_idx.shape[0]), 1))
    chance_ok = bool(
        res_static["shuffled_top1"] <= chance_ceiling
        and res_tangent["shuffled_top1"] <= chance_ceiling
        and res_static.get("shuffled_fit_top1", 0.0) <= chance_ceiling
        and res_tangent.get("shuffled_fit_top1", 0.0) <= chance_ceiling
    )

    return {
        "tau": int(tau),
        "seed": int(seed),
        "n_total": int(n),
        "n_train": int(train_idx.shape[0]),
        "n_holdout": int(hold_idx.shape[0]),
        "split_mode": split_mode,
        "static": res_static,
        "tangent": res_tangent,
        "delta": {
            "top1": float(res_tangent["top1"] - res_static["top1"]),
            "top5": float(res_tangent.get("top5", 0.0) - res_static.get("top5", 0.0)),
            "mean_cosine": float(res_tangent["mean_cosine"] - res_static["mean_cosine"]),
        },
        "tangent_beats_static": bool(
            res_tangent["top1"] > res_static["top1"]
            or res_tangent["mean_cosine"] > res_static["mean_cosine"]
        ),
        "chance_control_ok": chance_ok,
    }


def run_platonic_ablation_on_trajectories(
    trajectories: Sequence[Dict[str, Any]],
    *,
    tau: int = 1,
    view_fn: Optional[Callable[[Dict[str, Any]], Any]] = None,
    holdout_frac: float = 0.25,
    seed: int = 0,
    top_k: Sequence[int] = (1, 5),
) -> Dict[str, Any]:
    """Convenience wrapper: extract pairs from trajectories and run ablation."""
    pairs = extract_trajectory_pairs(trajectories, tau=tau, view_fn=view_fn)
    out = ablate_static_vs_tangent(
        pairs["x_static"],
        pairs["y_static"],
        pairs["x_tangent"],
        pairs["y_tangent"],
        episode_ids=pairs["episode_ids"],
        holdout_frac=holdout_frac,
        seed=seed,
        tau=tau,
        top_k=top_k,
    )
    out["n_episodes"] = len({str(e) for e in pairs["episode_ids"]})
    return out


def _synthetic_ablation_demo(seed: int = 0, tau: int = 1) -> Dict[str, Any]:
    """Deterministic multi-episode trajectory benchmark comparing static vs tangent."""
    _need_numpy()
    rng = np.random.default_rng(seed)
    d_x, d_y = 24, 32
    q_mat, _ = np.linalg.qr(rng.normal(size=(d_y, d_x)))
    q_mat = q_mat.T
    trajs: List[Dict[str, Any]] = []
    for ep in range(24):
        anchor_x = rng.normal(0.0, 2.5, size=(d_x,))
        anchor_y = rng.normal(0.0, 2.5, size=(d_y,))
        z = rng.normal(0.0, 0.5, size=(d_x,))
        y = z @ q_mat
        steps: List[Dict[str, Any]] = []
        for t in range(16):
            steps.append({
                "t": t,
                "z_t": (z + anchor_x + rng.normal(0.0, 0.03, size=(d_x,))).tolist(),
                "y_t": (y + anchor_y + rng.normal(0.0, 0.03, size=(d_y,))).tolist(),
            })
            step_vec = rng.normal(0.0, 0.6, size=(d_x,))
            z = z + step_vec
            y = z @ q_mat
        trajs.append({"episode_id": f"synth_{ep}", "steps": steps})
    res = run_platonic_ablation_on_trajectories(trajs, tau=tau, seed=seed)
    res["source"] = "synthetic_multi_episode"
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="awpredict.platonic_svd",
        description="Clean-room Platonic SVD static vs tangent ablation",
    )
    ap.add_argument("--input", help="trajectory JSON/JSONL file with z_t (and optional y_t)")
    ap.add_argument("--tau", type=int, default=1, help="tangent displacement horizon")
    ap.add_argument("--holdout-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="optional JSON output path")
    ap.add_argument("--json", action="store_true", help="print JSON output")
    args = ap.parse_args(argv)

    try:
        if args.input:
            raw = Path(args.input).read_text(encoding="utf-8")
            if args.input.endswith(".jsonl"):
                data = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
            else:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    data = parsed.get("episodes") or parsed.get("trajectories") or [parsed]
                elif isinstance(parsed, list):
                    data = parsed
                else:
                    raise ValueError("unrecognized trajectory JSON root")
            res = run_platonic_ablation_on_trajectories(
                data,
                tau=args.tau,
                holdout_frac=args.holdout_frac,
                seed=args.seed,
            )
            res["source"] = str(args.input)
        else:
            res = _synthetic_ablation_demo(seed=args.seed, tau=args.tau)
    except Exception as exc:
        print(f"platonic_svd error: {exc}", file=sys.stderr)
        return 2

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")

    if args.json or not args.out:
        print(json.dumps(res, indent=2))
    else:
        st, tg = res["static"], res["tangent"]
        print(
            f"platonic_svd tau={res['tau']} n_holdout={res['n_holdout']}: "
            f"static top1={st['top1']:.3f} cos={st['mean_cosine']:.3f} | "
            f"tangent top1={tg['top1']:.3f} cos={tg['mean_cosine']:.3f} | "
            f"shuffled_top1={tg['shuffled_top1']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
