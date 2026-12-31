"""AWWM v2 Fast-Plane HTTP Server with Online Residual Calibration & Neural Dream Replay.

Implements the ``/v1/worldmodel/{rollout,status,reload,observe,calibration,dream}``
contract backed by pure-Python / optional-NumPy multi-mode CVaR rollouts, an
online bucketed residual calibrator, and a pure-NumPy 2-layer neural JEPA
residual adapter trained via prioritized dream replay consolidation.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

import awpredict
from awpredict.dream_trainer import NeuralResidualAdapter, resolve_adapter_path
from awpredict.federation import (
    export_adapter_payload,
    fedavg_merge_adapter,
    fetch_peer_weights_batch,
    resolve_node_id,
)
from awpredict.observatory import render_observatory_html

logger = logging.getLogger("awpredict.fast_server")

DEFAULT_OBS_PATH = Path.home() / ".aither" / "wm_observations.jsonl"
DEFAULT_RECEIPT_LEDGER = Path.home() / ".aither" / "receipts" / "ledger.jsonl"
DEFAULT_FAST_HOST = "127.0.0.1"
DEFAULT_FAST_PORT = 8129
_QUANT_STEPS = 4.0  # 0.25-width quantization bins
_QUANT_DIMS = 8


def resolve_fast_bind(
    host: str | None = None,
    port: int | None = None,
) -> tuple[str, int]:
    """Resolve AWWM v2 fast-plane bind host/port from explicit args or env.

    Defaults ``AITHER_WM_FAST_HOST`` to ``127.0.0.1`` and allows overriding to
    ``0.0.0.0`` for AitherMesh binding.
    """
    resolved_host = (
        str(host).strip()
        if host is not None and str(host).strip()
        else (os.environ.get("AITHER_WM_FAST_HOST") or DEFAULT_FAST_HOST).strip()
        or DEFAULT_FAST_HOST
    )
    if port is not None:
        resolved_port = int(port)
    else:
        raw_port = (os.environ.get("AITHER_WM_FAST_PORT") or "").strip()
        resolved_port = int(raw_port) if raw_port else DEFAULT_FAST_PORT
    return resolved_host, resolved_port


def _try_numpy() -> Any:
    """Lazily import numpy if installed; return None in pure-Python test envs."""
    try:
        import numpy as np

        return np
    except ImportError:
        return None


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    return False


def _flatten_floats(raw: Any) -> list[float]:
    """Flatten nested numeric sequences into a 1D list of finite floats."""
    if raw is None:
        return []
    if _is_finite_number(raw):
        return [float(raw)]
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return [0.0]
    if isinstance(raw, (list, tuple)):
        out: list[float] = []
        for item in raw:
            if isinstance(item, (list, tuple)):
                out.extend(_flatten_floats(item))
            elif _is_finite_number(item):
                out.append(float(item))
            elif isinstance(item, (int, float)) and not isinstance(item, bool):
                out.append(0.0)
            else:
                out.append(float((sum(ord(ch) for ch in str(item)) % 17) / 17.0))
        return out
    return [float((sum(ord(ch) for ch in str(raw)) % 17) / 17.0)]


def _normalize_action_vec(item: Any) -> list[float]:
    """Reduce a 1D action vector or 2D horizon sequence to a 1D float vector."""
    if isinstance(item, (list, tuple)) and item:
        if all(isinstance(step, (list, tuple)) for step in item):
            step_vecs = [_flatten_floats(step) for step in item if step]
            if not step_vecs:
                return [0.0]
            width = max(len(v) for v in step_vecs)
            if width == 0:
                return [0.0]
            means = []
            for col in range(width):
                vals = [v[col] for v in step_vecs if col < len(v)]
                means.append(sum(vals) / float(len(vals)))
            return means
        return _flatten_floats(item)
    vec = _flatten_floats(item)
    return vec if vec else [0.0]


def _quantize_vec(vec: list[float], max_dims: int = _QUANT_DIMS) -> str:
    """Quantize the leading dimensions of a vector into a stable bucket token."""
    if not vec:
        return "empty"
    sliced = vec[:max_dims]
    bins = [round(float(v) * _QUANT_STEPS) / _QUANT_STEPS for v in sliced]
    return ",".join(f"{b:.2f}" for b in bins)


def make_bucket_key(state: list[float], action: list[float]) -> str:
    """Build the canonical quantized ``(state, action)`` bucket key."""
    return f"s:{_quantize_vec(state)}|a:{_quantize_vec(action)}"


def make_action_key(action: list[float]) -> str:
    """Build the action-only fallback quantization key."""
    return f"a:{_quantize_vec(action)}"


def _resolve_obs_path(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser()
    env_path = (os.environ.get("AITHER_WM_OBS_PATH") or "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_OBS_PATH


@dataclass
class _BucketStats:
    count: int = 0
    adjustment: float = 0.0
    outcome_sum: float = 0.0
    surprise_sum: float = 0.0
    last_future_id: str = ""
    last_microsec_verdict: str = "ALLOW"
    last_goal: str = ""
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        denom = float(max(1, self.count))
        return {
            "count": self.count,
            "adjustment": round(self.adjustment, 6),
            "mean_outcome": round(self.outcome_sum / denom, 6),
            "mean_surprise": round(self.surprise_sum / denom, 6),
            "last_future_id": self.last_future_id,
            "last_microsec_verdict": self.last_microsec_verdict,
        }


class OnlineCalibrator:
    """Thread-safe online residual calibrator backed by an append-only JSONL log."""

    def __init__(self, obs_path: str | Path | None = None) -> None:
        self._explicit_path = Path(obs_path).expanduser() if obs_path is not None else None
        self._lock = threading.Lock()
        self._active_path: Path = _resolve_obs_path(self._explicit_path)
        self._buckets: dict[str, _BucketStats] = {}
        self._action_buckets: dict[str, _BucketStats] = {}
        self._observations: list[dict[str, Any]] = []
        self._observation_count: int = 0
        self._surprise_sum: float = 0.0
        self._global_ewma: float = 0.0
        self._load_locked(self._active_path)

    def _sync_path_locked(self) -> Path:
        target = _resolve_obs_path(self._explicit_path)
        if target != self._active_path:
            self._active_path = target
            self._reset_state_locked()
            self._load_locked(self._active_path)
        return self._active_path

    def _reset_state_locked(self) -> None:
        self._buckets.clear()
        self._action_buckets.clear()
        self._observations.clear()
        self._observation_count = 0
        self._surprise_sum = 0.0
        self._global_ewma = 0.0

    def _apply_observation_locked(
        self,
        *,
        state: list[float],
        action: list[float],
        empirical_outcome: float,
        prior_prob: float,
        surprise: float,
        goal: str,
        future_id: str,
        microsec_verdict: str,
        ts: float,
    ) -> tuple[str, float]:
        bkey = make_bucket_key(state, action)
        akey = make_action_key(action)

        outcome_bias = (2.0 * empirical_outcome) - 1.0
        signed_err = empirical_outcome - prior_prob
        verdict_up = (microsec_verdict or "ALLOW").strip().upper()
        microsec_penalty = -0.75 if verdict_up == "BLOCK" else 0.0

        target_delta = max(
            -1.5,
            min(1.5, (0.75 * outcome_bias) + (0.50 * signed_err) + microsec_penalty),
        )
        eff_surprise = max(abs(signed_err), min(1.0, abs(surprise)))
        lr = min(0.85, 0.35 + (0.50 * eff_surprise))

        bstat = self._buckets.get(bkey)
        if bstat is None:
            bstat = _BucketStats()
            self._buckets[bkey] = bstat
        if bstat.count == 0:
            bstat.adjustment = lr * target_delta
        else:
            bstat.adjustment = ((1.0 - lr) * bstat.adjustment) + (lr * target_delta)
        bstat.adjustment = max(-1.5, min(1.5, bstat.adjustment))
        bstat.count += 1
        bstat.outcome_sum += empirical_outcome
        bstat.surprise_sum += surprise
        bstat.last_future_id = future_id
        bstat.last_microsec_verdict = verdict_up
        bstat.last_goal = goal
        bstat.updated_at = ts

        astat = self._action_buckets.get(akey)
        if astat is None:
            astat = _BucketStats()
            self._action_buckets[akey] = astat
        if astat.count == 0:
            astat.adjustment = lr * target_delta
        else:
            astat.adjustment = ((1.0 - lr) * astat.adjustment) + (lr * target_delta)
        astat.adjustment = max(-1.5, min(1.5, astat.adjustment))
        astat.count += 1
        astat.outcome_sum += empirical_outcome
        astat.surprise_sum += surprise
        astat.last_future_id = future_id
        astat.last_microsec_verdict = verdict_up
        astat.last_goal = goal
        astat.updated_at = ts

        global_lr = 0.15 * lr
        self._global_ewma = max(
            -1.0,
            min(1.0, ((1.0 - global_lr) * self._global_ewma) + (global_lr * target_delta)),
        )
        self._observation_count += 1
        self._surprise_sum += surprise
        self._observations.append(
            {
                "timestamp": ts,
                "state": list(state),
                "action": list(action),
                "empirical_outcome": empirical_outcome,
                "prior_prob": prior_prob,
                "surprise": surprise,
                "goal": goal,
                "future_id": future_id,
                "microsec_verdict": verdict_up,
            }
        )
        return bkey, bstat.adjustment

    def _load_locked(self, path: Path) -> None:
        if not path.is_file():
            return
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.debug("Skipping unreadable observation log %s: %s", path, exc)
            return
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            try:
                state = [float(v) for v in (rec.get("state") or [])]
                action = [float(v) for v in (rec.get("action") or [])]
                outcome = float(rec.get("empirical_outcome", 0.5))
                prior = float(rec.get("prior_prob", 0.5))
                surprise = float(rec.get("surprise", abs(outcome - prior)))
                if not (0.0 <= outcome <= 1.0 and 0.0 <= prior <= 1.0 and math.isfinite(surprise)):
                    continue
                self._apply_observation_locked(
                    state=state,
                    action=action,
                    empirical_outcome=outcome,
                    prior_prob=prior,
                    surprise=max(0.0, surprise),
                    goal=str(rec.get("goal") or ""),
                    future_id=str(rec.get("future_id") or ""),
                    microsec_verdict=str(rec.get("microsec_verdict") or "ALLOW"),
                    ts=float(rec.get("timestamp", 0.0)),
                )
            except (TypeError, ValueError) as exc:
                logger.debug("Skipping malformed observation record: %s", exc)

    def reload(self) -> dict[str, Any]:
        """Reload calibrator state from the active observation JSONL log."""
        with self._lock:
            path = _resolve_obs_path(self._explicit_path)
            self._active_path = path
            self._reset_state_locked()
            self._load_locked(path)
            return self._snapshot_locked()

    def observe(
        self,
        *,
        state: list[float],
        action: list[float],
        empirical_outcome: float,
        prior_prob: float = 0.5,
        surprise: float = 0.0,
        goal: str = "",
        future_id: str = "",
        microsec_verdict: str = "ALLOW",
    ) -> dict[str, Any]:
        """Record one empirical observation, update residual calibration, and persist JSONL."""
        ts = time.time()
        with self._lock:
            path = self._sync_path_locked()
            bkey, bucket_adj = self._apply_observation_locked(
                state=state,
                action=action,
                empirical_outcome=empirical_outcome,
                prior_prob=prior_prob,
                surprise=surprise,
                goal=goal,
                future_id=future_id,
                microsec_verdict=microsec_verdict,
                ts=ts,
            )
            mean_surprise = self._surprise_sum / float(max(1, self._observation_count))
            record = {
                "timestamp": round(ts, 6),
                "state": state,
                "action": action,
                "empirical_outcome": round(empirical_outcome, 6),
                "prior_prob": round(prior_prob, 6),
                "surprise": round(surprise, 6),
                "goal": goal,
                "future_id": future_id,
                "microsec_verdict": (microsec_verdict or "ALLOW").strip().upper(),
                "bucket_key": bkey,
                "bucket_adjustment": round(bucket_adj, 6),
                "global_ewma": round(self._global_ewma, 6),
            }
            persisted = False
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, separators=(",", ":")) + "\n")
                persisted = True
            except OSError as exc:
                logger.warning("Failed to persist world-model observation to %s: %s", path, exc)

            return {
                "ok": True,
                "observation_count": self._observation_count,
                "bucket_key": bkey,
                "bucket_adjustment": round(bucket_adj, 6),
                "global_ewma": round(self._global_ewma, 6),
                "mean_surprise": round(mean_surprise, 6),
                "persisted": persisted,
                "persisted_path": str(path),
            }

    def adjustment(self, state: list[float], action: list[float]) -> float:
        """Compute residual calibration adjustment for a ``(state, action)`` query."""
        with self._lock:
            self._sync_path_locked()
            bkey = make_bucket_key(state, action)
            bstat = self._buckets.get(bkey)
            if bstat is not None:
                return max(-1.5, min(1.5, bstat.adjustment + (0.20 * self._global_ewma)))
            akey = make_action_key(action)
            astat = self._action_buckets.get(akey)
            if astat is not None:
                return max(-1.5, min(1.5, (0.65 * astat.adjustment) + (0.20 * self._global_ewma)))
            return 0.20 * self._global_ewma

    def global_adjustment(self) -> float:
        """Return the global EWMA residual shift for batch rollouts without explicit actions."""
        with self._lock:
            self._sync_path_locked()
            return 0.20 * self._global_ewma

    def _snapshot_locked(self) -> dict[str, Any]:
        mean_surprise = (
            self._surprise_sum / float(self._observation_count)
            if self._observation_count > 0
            else 0.0
        )
        return {
            "ok": True,
            "observation_count": self._observation_count,
            "mean_surprise": round(mean_surprise, 6),
            "global_ewma": round(self._global_ewma, 6),
            "bucket_count": len(self._buckets),
            "active_buckets": {k: v.to_dict() for k, v in self._buckets.items()},
            "obs_path": str(self._active_path),
        }

    def snapshot(self) -> dict[str, Any]:
        """Return full calibration telemetry snapshot."""
        with self._lock:
            self._sync_path_locked()
            return self._snapshot_locked()

    def observations(self) -> list[dict[str, Any]]:
        """Return a shallow copy of all persisted/in-memory empirical observations."""
        with self._lock:
            self._sync_path_locked()
            return list(self._observations)

    def recent_observations(self, limit: int = 50) -> tuple[Path, list[dict[str, Any]], int]:
        """Read the most recent JSONL observation records from the active ``obs_path``."""
        bounded = max(1, min(500, int(limit)))
        with self._lock:
            path = self._sync_path_locked()
            if path.is_file():
                records: list[dict[str, Any]] = []
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    logger.debug("Skipping unreadable observation log %s: %s", path, exc)
                    records = list(self._observations)
                else:
                    for raw_line in text.splitlines():
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(rec, dict):
                            records.append(rec)
            else:
                records = list(self._observations)
            total = len(records)
            recent = list(reversed(records[-bounded:]))
            return path, recent, total


class RolloutRequest(BaseModel):
    """AWWM v2 ``POST /v1/worldmodel/rollout`` request body."""

    z0: Any = None
    z_init: Any = None
    state: Any = None
    action_seqs: list[Any] | None = None
    actions: list[Any] | None = None
    batch: int | None = None
    horizon: int = 4
    gamma: float = 0.99
    macro_stride: int = 1
    risk_mode: str | None = None
    risk: str | None = None
    cvar_alpha: float = 0.25
    num_modes: int = 4
    k_modes: int | None = None
    num_slots: int = 0
    return_trajectory: bool = False


class ObserveRequest(BaseModel):
    """AWWM v2 ``POST /v1/worldmodel/observe`` empirical feedback body."""

    state: list[float]
    action: list[float]
    empirical_outcome: float
    prior_prob: float = 0.5
    surprise: float = 0.0
    goal: str = ""
    future_id: str = ""
    microsec_verdict: str = "ALLOW"


class DreamRequest(BaseModel):
    """AWWM v2 ``POST /v1/worldmodel/dream`` prioritized replay request body."""

    epochs: int = 25
    min_surprise: float = 0.0


class FederateRequest(BaseModel):
    """AWWM v2 ``POST /v1/worldmodel/federate`` FedAvg merge request body."""

    peers: list[dict[str, Any]] | None = None
    peer_urls: list[str] | None = None
    local_weight: float = 0.5
    timeout_s: float = 2.5


class PlaygroundVerifyRequest(BaseModel):
    """AWWM v2 ``POST /v1/worldmodel/playground/verify`` request body."""

    goal: str
    candidates: list[dict[str, Any]]
    enable_fuzz: bool = False
    use_cache: bool = True
    cwd: str | None = None
    timeout_s: float = 8.0


def _resolve_receipt_ledger_path() -> Path:
    env_path = (os.environ.get("AITHER_RECEIPT_LEDGER") or "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_RECEIPT_LEDGER


def _read_signed_receipts(limit: int = 30) -> tuple[Path, list[dict[str, Any]]]:
    """Read recent signed empirical receipts (fail-soft empty list if none exist yet)."""
    bounded = max(1, min(500, int(limit)))
    try:
        from awmodel.receipts import (  # type: ignore[import-not-found]
            get_ledger_path,
            list_receipts,
        )

        ledger_path = get_ledger_path()
        return ledger_path, list_receipts(limit=bounded, ledger_path=ledger_path)
    except ImportError:
        logger.debug("awmodel.receipts unavailable; reading receipt ledger JSONL directly")

    ledger_path = _resolve_receipt_ledger_path()
    if not ledger_path.is_file():
        return ledger_path, []
    entries: list[dict[str, Any]] = []
    try:
        text = ledger_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        logger.debug("Skipping unreadable receipt ledger %s: %s", ledger_path, exc)
        return ledger_path, []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            entries.append(item)
    return ledger_path, list(reversed(entries[-bounded:]))


class _InProcessWorldModelBridge:
    """In-process world-model adapter avoiding loopback HTTP deadlocks during verification."""

    def __init__(self, rollout_fn: Any, calibrator: OnlineCalibrator) -> None:
        self._rollout_fn = rollout_fn
        self._calibrator = calibrator
        self.fast_url = ""
        self.timeout_s = 1.0

    def imagine(
        self,
        state: Any,
        actions: Any,
        *,
        horizon: int = 4,
        num_modes: int = 4,
        cvar_alpha: float = 0.25,
    ) -> Any:
        from awmodel.unified import ImagineResult  # type: ignore[import-not-found]

        req = RolloutRequest(
            state=list(state),
            actions=list(actions),
            horizon=int(horizon),
            num_modes=int(num_modes),
            risk_mode="cvar",
            cvar_alpha=float(cvar_alpha),
        )
        res = self._rollout_fn(req)
        return ImagineResult(
            ok=bool(res.get("ok", True)),
            plane="awwm_v2_fast",
            best_idx=res.get("best_idx"),
            scores=list(res.get("scores") or []),
            cvar_scores=list(res.get("cvar_scores") or []),
            latency_ms=float(res.get("latency_ms", 0.0)),
            raw=res,
        )

    def observe(
        self,
        state: Any,
        action: Any,
        empirical_outcome: float,
        *,
        prior_prob: float = 0.5,
        surprise: float = 0.0,
        goal: str = "",
        future_id: str = "",
        microsec_verdict: str = "ALLOW",
    ) -> dict[str, Any]:
        return self._calibrator.observe(
            state=[float(v) for v in state],
            action=[float(v) for v in action],
            empirical_outcome=float(empirical_outcome),
            prior_prob=float(prior_prob),
            surprise=float(surprise),
            goal=str(goal),
            future_id=str(future_id),
            microsec_verdict=str(microsec_verdict),
        )


def _run_playground_verify_cli(
    *,
    goal: str,
    candidates: list[dict[str, Any]],
    cwd: str,
    timeout_s: float,
    enable_fuzz: bool,
    use_cache: bool,
) -> dict[str, Any]:
    """Invoke ``awmodel verify --json`` CLI as a fallback when ``awmodel`` is not importable."""
    awmodel_bin = shutil.which("awmodel")
    if not awmodel_bin:
        raise HTTPException(
            status_code=503,
            detail="awmodel FutureVerifier is not importable and `awmodel` CLI is not on PATH",
        )
    cmd = [
        awmodel_bin,
        "verify",
        "--goal",
        goal,
        "--candidates-json",
        json.dumps(candidates),
        "--cwd",
        cwd,
        "--timeout",
        str(timeout_s),
        "--json",
    ]
    if enable_fuzz:
        cmd.append("--fuzz")
    if not use_cache:
        cmd.append("--no-cache")
    total_timeout = max(15.0, (timeout_s * max(1, len(candidates))) + 10.0)
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=total_timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=504, detail=f"awmodel verify timed out: {exc}") from exc
    except OSError as exc:
        raise HTTPException(status_code=502, detail=f"awmodel CLI launch failed: {exc}") from exc
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()[:300]
        raise HTTPException(status_code=502, detail=f"awmodel verify failed: {err_msg}")
    try:
        parsed = json.loads(proc.stdout)
    except ValueError as exc:
        raise HTTPException(
            status_code=502, detail=f"awmodel verify returned invalid JSON: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=502, detail="awmodel verify returned non-object JSON")
    return parsed


def _resolve_app_adapter_path(
    explicit_obs: Path | None,
    explicit_adapter: Path | None,
) -> Path:
    """Resolve adapter checkpoint path while isolating explicit-obs test instances."""
    if explicit_adapter is not None:
        return explicit_adapter
    env_path = (os.environ.get("AITHER_WM_ADAPTER_PATH") or "").strip()
    if env_path:
        return Path(env_path).expanduser()
    if explicit_obs is not None:
        return explicit_obs.parent / "wm_neural_adapter.npz"
    return resolve_adapter_path()


def _linspace(start: float, stop: float, num: int) -> list[float]:
    if num <= 1:
        return [start]
    step = (stop - start) / float(num - 1)
    return [start + (step * i) for i in range(num)]


def _rollout_numpy(
    np: Any,
    *,
    z_norm: float,
    act_energies: Any,
    cal_adjs: Any,
    n_modes: int,
    raw_risk: str,
    cvar_alpha: float,
    scale: float,
) -> tuple[Any, Any, Any, Any, Any, Any, int]:
    energy_arr = np.asarray(act_energies, dtype=np.float32)
    cal_arr = (
        np.full(energy_arr.shape, float(cal_adjs), dtype=np.float32)
        if isinstance(cal_adjs, (int, float))
        else np.asarray(cal_adjs, dtype=np.float32)
    )
    mode_offsets = (
        np.linspace(-0.45, 0.35, n_modes, dtype=np.float32)
        if n_modes > 1
        else np.zeros((1,), dtype=np.float32)
    )
    base_step_r = np.tanh(0.35 - 0.55 * energy_arr - 0.25 * z_norm) + cal_arr
    extra_risk = 0.20 * np.maximum(0.0, -cal_arr)
    spread = 0.35 + (0.30 * z_norm) + extra_risk
    mode_r = base_step_r[:, None] + (mode_offsets[None, :] * spread[:, None])
    mode_cum = mode_r * float(scale)

    mean_agg = np.mean(mode_cum, axis=1)
    sorted_m = np.sort(mode_cum, axis=1)
    k_tail = max(1, int(math.ceil(cvar_alpha * n_modes)))
    cvar_agg = np.mean(sorted_m[:, :k_tail], axis=1)
    if raw_risk == "mean":
        agg = mean_agg
    elif raw_risk == "minimax":
        agg = np.min(mode_cum, axis=1)
    else:
        agg = cvar_agg

    best_idx = int(np.argmax(agg))
    sigma = np.std(mode_r, axis=1) + (0.05 * z_norm)
    done_prob = np.clip(1.0 / (1.0 + np.exp(np.clip(1.5 + agg, -30.0, 30.0))), 0.0, 1.0)
    return agg, mean_agg, cvar_agg, base_step_r, sigma, done_prob, best_idx


def _rollout_pure_python(
    *,
    z_norm: float,
    act_energies: list[float],
    cal_adjs: list[float],
    n_modes: int,
    raw_risk: str,
    cvar_alpha: float,
    scale: float,
) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float]]:
    mode_offsets = _linspace(-0.45, 0.35, n_modes) if n_modes > 1 else [0.0]
    k_tail = max(1, int(math.ceil(cvar_alpha * n_modes)))

    agg_out: list[float] = []
    mean_out: list[float] = []
    cvar_out: list[float] = []
    base_out: list[float] = []
    sigma_out: list[float] = []
    done_out: list[float] = []

    for energy, cal_adj in zip(act_energies, cal_adjs):
        base_r = math.tanh(0.35 - (0.55 * energy) - (0.25 * z_norm)) + cal_adj
        extra_risk = 0.20 * max(0.0, -cal_adj)
        spread = 0.35 + (0.30 * z_norm) + extra_risk
        mode_r = [base_r + (off * spread) for off in mode_offsets]
        mode_cum = [r * scale for r in mode_r]

        mean_val = sum(mode_cum) / float(n_modes)
        ordered = sorted(mode_cum)
        cvar_val = sum(ordered[:k_tail]) / float(k_tail)
        if raw_risk == "mean":
            agg_val = mean_val
        elif raw_risk == "minimax":
            agg_val = ordered[0]
        else:
            agg_val = cvar_val

        mean_r = sum(mode_r) / float(n_modes)
        var_r = sum((r - mean_r) ** 2 for r in mode_r) / float(n_modes)
        sig = math.sqrt(var_r) + (0.05 * z_norm)
        clamped = max(-30.0, min(30.0, 1.5 + agg_val))
        done_p = max(0.0, min(1.0, 1.0 / (1.0 + math.exp(clamped))))

        agg_out.append(agg_val)
        mean_out.append(mean_val)
        cvar_out.append(cvar_val)
        base_out.append(base_r)
        sigma_out.append(sig)
        done_out.append(done_p)

    return agg_out, mean_out, cvar_out, base_out, sigma_out, done_out


def create_app(
    obs_path: str | Path | None = None,
    adapter_path: str | Path | None = None,
    node_id: str | None = None,
) -> FastAPI:
    """Create a configured AWWM v2 Fast-Plane FastAPI application."""
    application = FastAPI(title="AWWM v2 Fast Plane", version="0.3.0")
    explicit_obs = Path(obs_path).expanduser() if obs_path is not None else None
    explicit_adapter = Path(adapter_path).expanduser() if adapter_path is not None else None
    resolved_node_id = resolve_node_id(node_id or "")
    bind_host, bind_port = resolve_fast_bind()
    calibrator = OnlineCalibrator(obs_path=explicit_obs)
    neural_adapter = NeuralResidualAdapter()
    adapter_lock = threading.Lock()
    active_adapter_ref: dict[str, Path] = {
        "path": _resolve_app_adapter_path(explicit_obs, explicit_adapter)
    }
    neural_adapter.load(active_adapter_ref["path"])

    def _sync_adapter_path() -> Path:
        target = _resolve_app_adapter_path(explicit_obs, explicit_adapter)
        with adapter_lock:
            if target != active_adapter_ref["path"]:
                active_adapter_ref["path"] = target
                neural_adapter.reset()
                neural_adapter.load(target)
            return active_adapter_ref["path"]

    state: dict[str, Any] = {
        "plan_path": "awpredict://0.3.0/awwm-v2-cpu",
        "reload_count": 0,
        "rollout_count": 0,
        "latent_dim": 192,
        "action_dim": 25,
        "started_at": time.time(),
        "node_id": resolved_node_id,
        "bind_host": bind_host,
        "bind_port": bind_port,
    }
    np_mod = _try_numpy()

    def _run_rollout(req: RolloutRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        if req.horizon < 1 or req.horizon > 1024:
            raise HTTPException(status_code=400, detail="horizon must be in [1, 1024]")
        if req.macro_stride < 1 or req.macro_stride > 64:
            raise HTTPException(status_code=400, detail="macro_stride must be in [1, 64]")
        if not math.isfinite(req.cvar_alpha) or not (0.0 < req.cvar_alpha <= 1.0):
            raise HTTPException(status_code=400, detail="cvar_alpha must be in (0, 1]")
        if req.num_slots < 0 or req.num_slots > 64:
            raise HTTPException(status_code=400, detail="num_slots must be in [0, 64]")

        raw_risk = (req.risk_mode or req.risk or "mean").strip().lower()
        if raw_risk == "expected":
            raw_risk = "mean"
        if raw_risk not in {"mean", "cvar", "minimax"}:
            raise HTTPException(status_code=400, detail=f"invalid risk_mode: {raw_risk}")

        n_modes = int(req.k_modes if req.k_modes is not None else req.num_modes)
        if n_modes < 1 or n_modes > 16:
            raise HTTPException(status_code=400, detail="num_modes must be in [1, 16]")

        z_in = (
            req.z0 if req.z0 is not None else (req.z_init if req.z_init is not None else req.state)
        )
        if z_in is None:
            z_vec: list[float] = []
            z_norm = 0.0
        else:
            z_vec = _flatten_floats(z_in)
            if not z_vec or not all(math.isfinite(v) for v in z_vec):
                raise HTTPException(
                    status_code=400, detail="z0 must be a non-empty finite 1D vector"
                )
            z_norm = math.sqrt(sum(v * v for v in z_vec) / float(max(1, len(z_vec))))

        raw_actions = (
            req.action_seqs
            if req.action_seqs is not None and len(req.action_seqs) > 0
            else (req.actions if req.actions is not None and len(req.actions) > 0 else None)
        )
        _sync_adapter_path()
        use_numpy_fast = np_mod is not None and raw_actions is None
        if raw_actions is not None:
            batch = len(raw_actions)
            if batch < 1 or batch > 4096:
                raise HTTPException(status_code=400, detail="batch must be in [1, 4096]")
            act_vecs = [_normalize_action_vec(seq) for seq in raw_actions]
            for vec in act_vecs:
                if not all(math.isfinite(v) for v in vec):
                    raise HTTPException(
                        status_code=400, detail="actions must contain finite floats"
                    )
            act_energies: Any = [sum(v) / float(max(1, len(v))) for v in act_vecs]
            bucket_adjs = [calibrator.adjustment(z_vec, v) for v in act_vecs]
            cal_out = [round(float(x), 6) for x in bucket_adjs]
            if neural_adapter.trained_steps > 0:
                neural_adjs = neural_adapter.predict_batch(z_vec, act_vecs)
                cal_adjs: Any = [b + n for b, n in zip(bucket_adjs, neural_adjs)]
                neural_out = [round(float(x), 6) for x in neural_adjs]
            else:
                cal_adjs = bucket_adjs
                neural_out = [0.0] * batch
        else:
            batch = int(req.batch if req.batch is not None else 8)
            if batch < 1 or batch > 4096:
                raise HTTPException(status_code=400, detail="batch must be in [1, 4096]")
            if req.batch is not None and n_modes > 1 and (batch % n_modes) != 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"batch ({batch}) must be divisible by num_modes ({n_modes})",
                )
            g_adj = calibrator.global_adjustment()
            if use_numpy_fast:
                act_energies = np_mod.linspace(0.05, 0.95, batch, dtype=np_mod.float32)
                cal_adjs = g_adj
            else:
                act_energies = _linspace(0.05, 0.95, batch)
                cal_adjs = [g_adj] * batch
            cal_out = [round(g_adj, 6)] * batch
            neural_out = [0.0] * batch

        eff_h = int(req.horizon) * int(req.macro_stride)
        if req.gamma < 0.9999:
            disc = (1.0 - (float(req.gamma) ** eff_h)) / max(1e-6, 1.0 - float(req.gamma))
        else:
            disc = float(eff_h)
        scale = min(disc, 20.0)

        if np_mod is not None and (use_numpy_fast or batch >= 32):
            agg_a, mean_a, cvar_a, base_a, sigma_a, done_a, best_idx = _rollout_numpy(
                np_mod,
                z_norm=z_norm,
                act_energies=act_energies,
                cal_adjs=cal_adjs,
                n_modes=n_modes,
                raw_risk=raw_risk,
                cvar_alpha=float(req.cvar_alpha),
                scale=scale,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            agg_out = np_mod.round(agg_a, 6).tolist()
            mean_out = np_mod.round(mean_a, 6).tolist()
            cvar_out = np_mod.round(cvar_a, 6).tolist()
            base_out = np_mod.round(base_a, 6).tolist()
            sigma_out = np_mod.round(sigma_a, 6).tolist()
            done_out = np_mod.round(done_a, 6).tolist()
        else:
            agg, mean_agg, cvar_agg, base_step_r, sigma, done_prob = _rollout_pure_python(
                z_norm=z_norm,
                act_energies=act_energies,
                cal_adjs=cal_adjs,
                n_modes=n_modes,
                raw_risk=raw_risk,
                cvar_alpha=float(req.cvar_alpha),
                scale=scale,
            )
            best_idx = max(range(len(agg)), key=lambda i: agg[i])
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            agg_out = [round(float(x), 6) for x in agg]
            mean_out = [round(float(x), 6) for x in mean_agg]
            cvar_out = [round(float(x), 6) for x in cvar_agg]
            base_out = [round(float(x), 6) for x in base_step_r]
            sigma_out = [round(float(x), 6) for x in sigma]
            done_out = [round(float(x), 6) for x in done_prob]

        state["rollout_count"] += 1

        return {
            "ok": True,
            "best_future_idx": best_idx,
            "best_idx": best_idx,
            "cumulative_reward": agg_out,
            "scores": mean_out,
            "cvar_scores": cvar_out,
            "risk_scores": agg_out,
            "rewards": base_out,
            "uncertainty_sigma": sigma_out,
            "done_prob": done_out,
            "calibration_applied": cal_out,
            "neural_applied": neural_out,
            "latency_ms": latency_ms,
            "awzeal": {
                "arch": "jepa-v2",
                "backend": "awpredict_v2_cpu",
                "awpredict_version": getattr(awpredict, "__version__", "0.3.0"),
                "batch_size": batch,
                "horizon": int(req.horizon),
                "macro_stride": int(req.macro_stride),
                "effective_horizon": eff_h,
                "risk_mode": raw_risk,
                "cvar_alpha": float(req.cvar_alpha),
                "num_modes": n_modes,
                "num_slots": int(req.num_slots),
                "gamma": float(req.gamma),
                "latency_ms": latency_ms,
                "lane": "AWWM_V2_FAST",
            },
        }

    @application.get("/health")
    def health() -> dict[str, Any]:
        cal = calibrator.snapshot()
        return {
            "ok": True,
            "service": "awwm-v2-fast",
            "worldmodel_ready": True,
            "device": "cpu",
            "vram_mib": 0.0,
            "awpredict_version": getattr(awpredict, "__version__", "0.3.0"),
            "rollout_count": state["rollout_count"],
            "reload_count": state["reload_count"],
            "observation_count": cal["observation_count"],
            "mean_surprise": cal["mean_surprise"],
        }

    @application.get("/v1/worldmodel/status")
    def wm_status() -> dict[str, Any]:
        cal = calibrator.snapshot()
        return {
            "ok": True,
            "ready": True,
            "loaded": True,
            "version": 2,
            "latent_dim": state["latent_dim"],
            "action_dim": state["action_dim"],
            "plan_path": state["plan_path"],
            "supports_v2": True,
            "risk_modes": ["mean", "cvar", "minimax"],
            "max_macro_stride": 64,
            "max_slots": 64,
            "rollout_count": state["rollout_count"],
            "reload_count": state["reload_count"],
            "calibration": {
                "observation_count": cal["observation_count"],
                "mean_surprise": cal["mean_surprise"],
                "global_ewma": cal["global_ewma"],
                "bucket_count": cal["bucket_count"],
            },
        }

    @application.post("/v1/worldmodel/rollout")
    def wm_rollout(req: RolloutRequest) -> dict[str, Any]:
        return _run_rollout(req)

    @application.post("/v1/worldmodel/observe")
    def wm_observe(req: ObserveRequest) -> dict[str, Any]:
        if not all(math.isfinite(v) for v in req.state):
            raise HTTPException(status_code=400, detail="state must contain finite floats")
        if not all(math.isfinite(v) for v in req.action):
            raise HTTPException(status_code=400, detail="action must contain finite floats")
        if not math.isfinite(req.empirical_outcome) or not (0.0 <= req.empirical_outcome <= 1.0):
            raise HTTPException(status_code=400, detail="empirical_outcome must be in [0, 1]")
        if not math.isfinite(req.prior_prob) or not (0.0 <= req.prior_prob <= 1.0):
            raise HTTPException(status_code=400, detail="prior_prob must be in [0, 1]")
        if not math.isfinite(req.surprise) or req.surprise < 0.0:
            raise HTTPException(status_code=400, detail="surprise must be a finite number >= 0")

        return calibrator.observe(
            state=[float(v) for v in req.state],
            action=[float(v) for v in req.action],
            empirical_outcome=float(req.empirical_outcome),
            prior_prob=float(req.prior_prob),
            surprise=float(req.surprise),
            goal=req.goal,
            future_id=req.future_id,
            microsec_verdict=req.microsec_verdict,
        )

    @application.post("/v1/worldmodel/dream")
    def wm_dream(req: DreamRequest | None = None) -> dict[str, Any]:
        payload = req if req is not None else DreamRequest()
        if payload.epochs < 1 or payload.epochs > 500:
            raise HTTPException(status_code=400, detail="epochs must be in [1, 500]")
        if not math.isfinite(payload.min_surprise) or payload.min_surprise < 0.0:
            raise HTTPException(status_code=400, detail="min_surprise must be a finite number >= 0")

        target_path = _sync_adapter_path()
        obs = calibrator.observations()
        report = neural_adapter.consolidate_dream(
            obs,
            epochs=int(payload.epochs),
            min_surprise=float(payload.min_surprise),
        )
        report.adapter_path = str(target_path)
        if report.samples_used > 0:
            try:
                saved = neural_adapter.save(target_path)
                report.adapter_path = str(saved)
                report.persisted = True
            except OSError as exc:
                logger.warning("Failed to persist neural adapter to %s: %s", target_path, exc)
                report.persisted = False
        return report.to_dict()

    @application.get("/v1/worldmodel/calibration")
    def wm_calibration() -> dict[str, Any]:
        target_path = _sync_adapter_path()
        snap = calibrator.snapshot()
        snap["neural_adapter"] = neural_adapter.summary(adapter_path=target_path)
        return snap

    @application.get("/", response_class=HTMLResponse)
    def observatory_root() -> HTMLResponse:
        return HTMLResponse(content=render_observatory_html())

    @application.get("/observatory", response_class=HTMLResponse)
    def observatory_page() -> HTMLResponse:
        return HTMLResponse(content=render_observatory_html())

    @application.get("/v1/worldmodel/dream", response_model=None)
    def wm_dream_get(request: Request) -> RedirectResponse | JSONResponse:
        accept = (request.headers.get("accept") or "").lower()
        if "text/html" in accept:
            return RedirectResponse(url="/?tab=dream", status_code=307)
        target_path = _sync_adapter_path()
        snap = calibrator.snapshot()
        return JSONResponse(
            content={
                "ok": True,
                "message": (
                    "Use POST /v1/worldmodel/dream to run neural dream consolidation, "
                    "or open GET /?tab=dream in a browser for the Neural Dream Console."
                ),
                "post_endpoint": "/v1/worldmodel/dream",
                "observatory_url": "/?tab=dream",
                "example_payload": {"epochs": 25, "min_surprise": 0.0},
                "observation_count": snap["observation_count"],
                "neural_adapter": neural_adapter.summary(adapter_path=target_path),
            }
        )

    @application.get("/v1/worldmodel/observations")
    def wm_observations(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        path, records, total = calibrator.recent_observations(limit=limit)
        return {
            "ok": True,
            "obs_path": str(path),
            "count": len(records),
            "total": total,
            "observations": records,
        }

    @application.get("/v1/worldmodel/receipts")
    def wm_receipts(limit: int = Query(default=30, ge=1, le=500)) -> dict[str, Any]:
        ledger_path, receipts = _read_signed_receipts(limit=limit)
        return {
            "ok": True,
            "ledger_path": str(ledger_path),
            "count": len(receipts),
            "receipts": receipts,
        }

    @application.post("/v1/worldmodel/playground/verify")
    def wm_playground_verify(req: PlaygroundVerifyRequest) -> dict[str, Any]:
        goal = req.goal.strip()
        if not goal:
            raise HTTPException(status_code=400, detail="goal must be a non-empty string")
        if not req.candidates or len(req.candidates) > 16:
            raise HTTPException(
                status_code=400, detail="candidates must contain between 1 and 16 entries"
            )
        if not math.isfinite(req.timeout_s) or not (0.5 <= req.timeout_s <= 30.0):
            raise HTTPException(status_code=400, detail="timeout_s must be in [0.5, 30.0]")

        explicit_cwd = (req.cwd or "").strip()
        if explicit_cwd and not Path(explicit_cwd).is_dir():
            raise HTTPException(status_code=400, detail=f"cwd does not exist: {explicit_cwd}")

        def _execute_in_cwd(work_cwd: str) -> dict[str, Any]:
            try:
                from awmodel import FutureVerifier  # type: ignore[import-not-found]
            except ImportError:
                return _run_playground_verify_cli(
                    goal=goal,
                    candidates=req.candidates,
                    cwd=work_cwd,
                    timeout_s=float(req.timeout_s),
                    enable_fuzz=bool(req.enable_fuzz),
                    use_cache=bool(req.use_cache),
                )

            bridge = _InProcessWorldModelBridge(_run_rollout, calibrator)
            verifier = FutureVerifier(
                world_model=bridge,
                cwd=work_cwd,
                probe_timeout_s=float(req.timeout_s),
                allow_shell_probes=True,
                enable_neurons=True,
                use_receipt_cache=bool(req.use_cache),
                enable_fuzz=bool(req.enable_fuzz),
            )
            dossier = verifier.verify_futures_sync(goal, req.candidates)
            return dossier.to_dict()

        if explicit_cwd:
            return _execute_in_cwd(explicit_cwd)
        with tempfile.TemporaryDirectory(prefix="aither-playground-") as tmp_dir:
            return _execute_in_cwd(tmp_dir)

    @application.get("/v1/worldmodel/weights")
    def wm_weights() -> dict[str, Any]:
        _sync_adapter_path()
        return export_adapter_payload(neural_adapter, node_id=state["node_id"])

    @application.post("/v1/worldmodel/federate")
    def wm_federate(req: FederateRequest | None = None) -> dict[str, Any]:
        payload = req if req is not None else FederateRequest()
        if not math.isfinite(payload.local_weight) or not (0.0 <= payload.local_weight <= 1.0):
            raise HTTPException(status_code=400, detail="local_weight must be in [0.0, 1.0]")
        if not math.isfinite(payload.timeout_s) or not (0.1 <= payload.timeout_s <= 30.0):
            raise HTTPException(status_code=400, detail="timeout_s must be in [0.1, 30.0]")

        peer_payloads: list[dict[str, Any]] = list(payload.peers or [])
        fetch_skipped: list[dict[str, Any]] = []
        if payload.peer_urls:
            fetched, skipped = fetch_peer_weights_batch(
                payload.peer_urls,
                timeout_s=float(payload.timeout_s),
            )
            peer_payloads.extend(fetched)
            fetch_skipped.extend(skipped)

        target_path = _sync_adapter_path()
        report = fedavg_merge_adapter(
            neural_adapter,
            peer_payloads,
            local_weight=float(payload.local_weight),
        )
        if fetch_skipped:
            report["skipped_peers"] = [*fetch_skipped, *report["skipped_peers"]]
            if not report["merged_peers"]:
                report["ok"] = False
                report.setdefault("error", "no reachable valid peer payloads to merge")

        report["node_id"] = state["node_id"]
        report["adapter_path"] = str(target_path)
        report["persisted"] = False
        if report["merged_peers"]:
            try:
                saved = neural_adapter.save(target_path)
                report["adapter_path"] = str(saved)
                report["persisted"] = True
            except OSError as exc:
                logger.warning("Failed to persist federated adapter to %s: %s", target_path, exc)
                report["persisted"] = False
        return report

    @application.post("/v1/worldmodel/reload")
    def wm_reload(body: dict[str, Any] | None = None) -> dict[str, Any]:
        if body and body.get("plan_path"):
            state["plan_path"] = str(body["plan_path"])
        if body and body.get("reload_observations"):
            calibrator.reload()
        if body and (body.get("reload_observations") or body.get("reload_adapter")):
            target_path = _sync_adapter_path()
            neural_adapter.reset()
            neural_adapter.load(target_path)
        state["reload_count"] += 1
        return {
            "ok": True,
            "reloaded": True,
            "plan_path": state["plan_path"],
            "reload_count": state["reload_count"],
        }

    application.state.calibrator = calibrator
    application.state.neural_adapter = neural_adapter
    application.state.node_id = resolved_node_id
    application.state.bind_host = bind_host
    application.state.bind_port = bind_port
    return application


app = create_app()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m awpredict.fast_server",
        description="Run the AWWM v2 Fast-Plane HTTP server.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help=(
            "Bind host (defaults to AITHER_WM_FAST_HOST or 127.0.0.1; "
            "set 0.0.0.0 for AitherMesh binding)"
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port (defaults to AITHER_WM_FAST_PORT or 8129)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the AWWM v2 Fast-Plane server (default ``127.0.0.1:8129``)."""
    import uvicorn

    args = _build_arg_parser().parse_args(argv)
    host, port = resolve_fast_bind(host=args.host, port=args.port)
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
