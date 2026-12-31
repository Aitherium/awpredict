"""Online Neural JEPA Residual Adapter with Prioritized Dream Replay Consolidation.

Pure-NumPy 2-layer ``tanh`` residual MLP trained via prioritized surprise-weighted
Adam replay over empirical world-model observations. Designed to run on CPU with
0.0 MiB GPU VRAM and sub-50 microsecond single-sample inference inside the AWWM v2
Fast-Plane server (``:8129``).
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger("awpredict.dream_trainer")

DEFAULT_ADAPTER_PATH = Path.home() / ".aither" / "wm_neural_adapter.npz"
_RESIDUAL_BOUND = 1.5
_GRAD_CLIP_NORM = 5.0


def resolve_adapter_path(explicit: str | Path | None = None) -> Path:
    """Resolve the active ``.npz`` checkpoint path for the neural residual adapter."""
    if explicit is not None:
        return Path(explicit).expanduser()
    env_path = (os.environ.get("AITHER_WM_ADAPTER_PATH") or "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_ADAPTER_PATH


def _fold_list(vec: Sequence[float], slot_dim: int) -> list[float]:
    """Fold an arbitrary-length numeric sequence into a normalized fixed-width list."""
    out = [0.0] * slot_dim
    n = len(vec)
    if n == 0 or slot_dim <= 0:
        return out
    if n <= slot_dim:
        for idx, raw in enumerate(vec):
            try:
                val = float(raw)
            except (TypeError, ValueError):
                val = 0.0
            if math.isfinite(val):
                out[idx] = math.tanh(val)
        return out
    counts = [0] * slot_dim
    for idx, raw in enumerate(vec):
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = 0.0
        if not math.isfinite(val):
            val = 0.0
        bucket = idx % slot_dim
        out[bucket] += val
        counts[bucket] += 1
    for i in range(slot_dim):
        c = counts[i]
        if c:
            out[i] = math.tanh(out[i] / c)
    return out


def _fold_vector(vec: Sequence[float], slot_dim: int) -> np.ndarray:
    """Fold an arbitrary-length numeric sequence into a normalized fixed-width slot."""
    return np.array(_fold_list(vec, slot_dim), dtype=np.float64)


def encode_state_action(
    state: Sequence[float],
    action: Sequence[float],
    in_dim: int = 16,
) -> np.ndarray:
    """Encode arbitrary ``(state, action)`` vectors into a continuous ``in_dim``-d feature."""
    state_dim = in_dim // 2
    action_dim = in_dim - state_dim
    return np.array(
        _fold_list(state, state_dim) + _fold_list(action, action_dim),
        dtype=np.float64,
    )


def encode_state_actions_batch(
    state: Sequence[float],
    actions: Sequence[Sequence[float]],
    in_dim: int = 16,
) -> np.ndarray:
    """Encode one state paired with a batch of candidate actions into ``(B, in_dim)``."""
    batch = len(actions)
    if batch == 0:
        return np.zeros((0, in_dim), dtype=np.float64)
    state_dim = in_dim // 2
    action_dim = in_dim - state_dim
    state_slot = _fold_list(state, state_dim)
    rows = [state_slot + _fold_list(act, action_dim) for act in actions]
    return np.array(rows, dtype=np.float64)


def residual_to_prob(delta: np.ndarray | float) -> np.ndarray | float:
    """Map residual adjustment ``delta in [-1.5, 1.5]`` to an outcome probability in ``[0, 1]``."""
    if isinstance(delta, np.ndarray):
        return np.clip(0.5 * (delta + 1.0), 0.0, 1.0)
    return max(0.0, min(1.0, 0.5 * (float(delta) + 1.0)))


@dataclass
class DreamReport:
    """Telemetry summary returned by :meth:`NeuralResidualAdapter.consolidate_dream`."""

    ok: bool
    samples_used: int
    samples_total: int
    epochs: int
    min_surprise: float
    trained_steps: int
    loss_before: float
    loss_after: float
    brier_before: float
    brier_after: float
    weight_norm: float
    latency_ms: float
    adapter_path: str = ""
    persisted: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize the consolidation report into a JSON-ready dictionary."""
        return {
            "ok": self.ok,
            "samples_used": self.samples_used,
            "samples_total": self.samples_total,
            "epochs": self.epochs,
            "min_surprise": round(self.min_surprise, 6),
            "trained_steps": self.trained_steps,
            "loss_before": round(self.loss_before, 6),
            "loss_after": round(self.loss_after, 6),
            "brier_before": round(self.brier_before, 6),
            "brier_after": round(self.brier_after, 6),
            "weight_norm": round(self.weight_norm, 6),
            "latency_ms": round(self.latency_ms, 4),
            "adapter_path": self.adapter_path,
            "persisted": self.persisted,
        }


class NeuralResidualAdapter:
    """Pure-NumPy 2-layer ``tanh`` residual MLP trained with surprise-weighted dream replay."""

    def __init__(
        self,
        in_dim: int = 16,
        hidden_dim: int = 32,
        lr: float = 0.05,
        l2: float = 1e-3,
        seed: int = 42,
    ) -> None:
        if in_dim < 2:
            raise ValueError("in_dim must be >= 2")
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be >= 1")
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError("lr must be a positive finite float")
        if l2 < 0.0 or not math.isfinite(l2):
            raise ValueError("l2 must be a non-negative finite float")

        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.l2 = float(l2)
        self.seed = int(seed)
        self._lock = threading.RLock()

        self._w1 = np.zeros((self.in_dim, self.hidden_dim), dtype=np.float64)
        self._b1 = np.zeros((self.hidden_dim,), dtype=np.float64)
        self._w2 = np.zeros((self.hidden_dim, 1), dtype=np.float64)
        self._b2 = np.zeros((1,), dtype=np.float64)
        self._trained_steps: int = 0
        self._last_loss_after: float = 0.0
        self._last_brier_after: float = 0.0
        self._last_samples_used: int = 0
        self._init_weights_locked()

    def _init_weights_locked(self) -> None:
        rng = np.random.default_rng(self.seed)
        scale1 = math.sqrt(2.0 / float(self.in_dim + self.hidden_dim))
        self._w1 = rng.normal(0.0, scale1, size=(self.in_dim, self.hidden_dim)).astype(np.float64)
        self._b1 = np.zeros((self.hidden_dim,), dtype=np.float64)
        self._w2 = rng.normal(0.0, 0.02, size=(self.hidden_dim, 1)).astype(np.float64)
        self._b2 = np.zeros((1,), dtype=np.float64)
        self._trained_steps = 0
        self._last_loss_after = 0.0
        self._last_brier_after = 0.0
        self._last_samples_used = 0

    def reset(self) -> None:
        """Re-initialize weights and clear training counters."""
        with self._lock:
            self._init_weights_locked()

    @property
    def trained_steps(self) -> int:
        """Total gradient consolidation steps completed."""
        with self._lock:
            return self._trained_steps

    @property
    def last_loss_after(self) -> float:
        """Weighted MSE loss recorded at the end of the latest dream replay."""
        with self._lock:
            return self._last_loss_after

    @property
    def last_brier_after(self) -> float:
        """Brier score recorded at the end of the latest dream replay."""
        with self._lock:
            return self._last_brier_after

    @property
    def weight_norm(self) -> float:
        """L2 norm across all MLP parameters (``W1, b1, W2, b2``)."""
        with self._lock:
            return self._weight_norm_locked()

    def _weight_norm_locked(self) -> float:
        sq = (
            float(np.sum(self._w1 * self._w1))
            + float(np.sum(self._b1 * self._b1))
            + float(np.sum(self._w2 * self._w2))
            + float(np.sum(self._b2 * self._b2))
        )
        return math.sqrt(max(0.0, sq))

    def encode(self, state: Sequence[float], action: Sequence[float]) -> np.ndarray:
        """Encode a single ``(state, action)`` pair into an ``in_dim``-d feature vector."""
        return encode_state_action(state, action, in_dim=self.in_dim)

    def predict(self, state: Sequence[float], action: Sequence[float]) -> float:
        """Predict bounded residual adjustment ``delta in [-1.5, +1.5]`` for one query."""
        feat = encode_state_action(state, action, in_dim=self.in_dim)
        with self._lock:
            w1 = self._w1
            b1 = self._b1
            w2_vec = self._w2[:, 0]
            b2_val = float(self._b2[0])
        hidden = np.tanh(feat @ w1 + b1)
        raw = float(hidden @ w2_vec) + b2_val
        return _RESIDUAL_BOUND * math.tanh(raw)

    def predict_prob(self, state: Sequence[float], action: Sequence[float]) -> float:
        """Predict empirical success probability in ``[0.0, 1.0]`` for one query."""
        return float(residual_to_prob(self.predict(state, action)))

    def predict_batch(
        self,
        state: Sequence[float],
        actions: Sequence[Sequence[float]],
    ) -> list[float]:
        """Predict bounded residual adjustments for a state paired with multiple actions."""
        if not actions:
            return []
        feats = encode_state_actions_batch(state, actions, in_dim=self.in_dim)
        with self._lock:
            w1 = self._w1
            b1 = self._b1
            w2_vec = self._w2[:, 0]
            b2_val = float(self._b2[0])
        hidden = np.tanh(feats @ w1 + b1)
        raw = hidden @ w2_vec + b2_val
        deltas = _RESIDUAL_BOUND * np.tanh(raw)
        return [float(val) for val in deltas.tolist()]

    def _forward_batch_locked(self, x_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = x_mat @ self._w1 + self._b1
        h = np.tanh(z1)
        z2 = h @ self._w2 + self._b2
        t2 = np.tanh(z2)
        pred = _RESIDUAL_BOUND * t2
        return h, t2, pred

    def _prepare_dataset(
        self,
        observations: Sequence[dict[str, Any]],
        min_surprise: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        feat_rows: list[np.ndarray] = []
        targets: list[float] = []
        outcomes: list[float] = []
        weights: list[float] = []

        for obs in observations:
            if not isinstance(obs, dict):
                continue
            try:
                outcome = float(obs.get("empirical_outcome", 0.5))
                prior = float(obs.get("prior_prob", 0.5))
                surprise_raw = obs.get("surprise")
                surprise = (
                    abs(outcome - prior) if surprise_raw is None else max(0.0, float(surprise_raw))
                )
            except (TypeError, ValueError):
                continue

            if not (
                math.isfinite(outcome)
                and 0.0 <= outcome <= 1.0
                and math.isfinite(prior)
                and 0.0 <= prior <= 1.0
                and math.isfinite(surprise)
            ):
                continue
            if surprise < min_surprise:
                continue

            state_raw = obs.get("state")
            action_raw = obs.get("action")
            state_vec = state_raw if isinstance(state_raw, (list, tuple)) else []
            action_vec = action_raw if isinstance(action_raw, (list, tuple)) else []
            feat_rows.append(encode_state_action(state_vec, action_vec, in_dim=self.in_dim))

            verdict = str(obs.get("microsec_verdict") or "ALLOW").strip().upper()
            target = (2.0 * outcome) - 1.0
            if verdict == "BLOCK":
                target = max(-1.25, target - 0.25)

            targets.append(target)
            outcomes.append(outcome)
            weights.append(1.0 + (2.0 * surprise))

        if not feat_rows:
            empty_x = np.zeros((0, self.in_dim), dtype=np.float64)
            empty_col = np.zeros((0, 1), dtype=np.float64)
            return empty_x, empty_col, empty_col, empty_col

        x_mat = np.vstack(feat_rows).astype(np.float64)
        y_col = np.asarray(targets, dtype=np.float64).reshape(-1, 1)
        o_col = np.asarray(outcomes, dtype=np.float64).reshape(-1, 1)
        w_arr = np.asarray(weights, dtype=np.float64).reshape(-1, 1)
        w_sum = float(np.sum(w_arr))
        w_norm = w_arr / max(1e-12, w_sum)
        return x_mat, y_col, o_col, w_norm

    def consolidate_dream(
        self,
        observations: Sequence[dict[str, Any]],
        *,
        epochs: int = 25,
        min_surprise: float = 0.0,
    ) -> DreamReport:
        """Run prioritized surprise-weighted Adam replay over empirical observations."""
        t0 = time.perf_counter()
        epochs_int = max(1, int(epochs))
        min_surp = max(0.0, float(min_surprise))
        total_obs = len(observations)

        x_mat, y_col, o_col, sw = self._prepare_dataset(observations, min_surprise=min_surp)
        samples_used = int(x_mat.shape[0])

        with self._lock:
            if samples_used == 0:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return DreamReport(
                    ok=True,
                    samples_used=0,
                    samples_total=total_obs,
                    epochs=epochs_int,
                    min_surprise=min_surp,
                    trained_steps=self._trained_steps,
                    loss_before=0.0,
                    loss_after=0.0,
                    brier_before=0.0,
                    brier_after=0.0,
                    weight_norm=self._weight_norm_locked(),
                    latency_ms=latency_ms,
                )

            _, _, pred_before = self._forward_batch_locked(x_mat)
            loss_before = float(np.sum(sw * ((pred_before - y_col) ** 2)))
            prob_before = residual_to_prob(pred_before)
            brier_before = float(np.mean((prob_before - o_col) ** 2))

            # Adam state scoped cleanly to each dream consolidation pass.
            params = [self._w1, self._b1, self._w2, self._b2]
            m_states = [np.zeros_like(p) for p in params]
            v_states = [np.zeros_like(p) for p in params]
            beta1 = 0.9
            beta2 = 0.999
            eps = 1e-8

            for step in range(1, epochs_int + 1):
                h, t2, pred = self._forward_batch_locked(x_mat)
                err = pred - y_col
                d_pred = 2.0 * sw * err
                d_z2 = d_pred * (_RESIDUAL_BOUND * (1.0 - (t2 * t2)))
                dw2 = (h.T @ d_z2) + (self.l2 * self._w2)
                db2 = np.sum(d_z2, axis=0)
                d_h = d_z2 @ self._w2.T
                d_z1 = d_h * (1.0 - (h * h))
                dw1 = (x_mat.T @ d_z1) + (self.l2 * self._w1)
                db1 = np.sum(d_z1, axis=0)

                grads = [dw1, db1, dw2, db2]
                grad_norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
                if grad_norm > _GRAD_CLIP_NORM:
                    clip_scale = _GRAD_CLIP_NORM / grad_norm
                    grads = [g * clip_scale for g in grads]

                b1_corr = 1.0 - (beta1**step)
                b2_corr = 1.0 - (beta2**step)
                for idx, (param, grad) in enumerate(zip(params, grads)):
                    m_states[idx] = (beta1 * m_states[idx]) + ((1.0 - beta1) * grad)
                    v_states[idx] = (beta2 * v_states[idx]) + ((1.0 - beta2) * (grad * grad))
                    m_hat = m_states[idx] / b1_corr
                    v_hat = v_states[idx] / b2_corr
                    param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

                self._trained_steps += 1

            _, _, pred_after = self._forward_batch_locked(x_mat)
            loss_after = float(np.sum(sw * ((pred_after - y_col) ** 2)))
            prob_after = residual_to_prob(pred_after)
            brier_after = float(np.mean((prob_after - o_col) ** 2))

            self._last_loss_after = loss_after
            self._last_brier_after = brier_after
            self._last_samples_used = samples_used
            w_norm = self._weight_norm_locked()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            return DreamReport(
                ok=True,
                samples_used=samples_used,
                samples_total=total_obs,
                epochs=epochs_int,
                min_surprise=min_surp,
                trained_steps=self._trained_steps,
                loss_before=loss_before,
                loss_after=loss_after,
                brier_before=brier_before,
                brier_after=brier_after,
                weight_norm=w_norm,
                latency_ms=latency_ms,
            )

    def save(self, path: str | Path | None = None) -> Path:
        """Atomically persist adapter weights and telemetry metadata to a ``.npz`` file."""
        target = resolve_adapter_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with self._lock:
            payload = {
                "w1": self._w1,
                "b1": self._b1,
                "w2": self._w2,
                "b2": self._b2,
                "in_dim": np.asarray([self.in_dim], dtype=np.int64),
                "hidden_dim": np.asarray([self.hidden_dim], dtype=np.int64),
                "lr": np.asarray([self.lr], dtype=np.float64),
                "l2": np.asarray([self.l2], dtype=np.float64),
                "trained_steps": np.asarray([self._trained_steps], dtype=np.int64),
                "last_loss_after": np.asarray([self._last_loss_after], dtype=np.float64),
                "last_brier_after": np.asarray([self._last_brier_after], dtype=np.float64),
                "last_samples_used": np.asarray([self._last_samples_used], dtype=np.int64),
            }
            try:
                with tmp_path.open("wb") as fh:
                    np.savez(fh, **payload)
                os.replace(tmp_path, target)
            except OSError:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError as cleanup_exc:
                        logger.debug(
                            "Failed to remove temp checkpoint %s: %s", tmp_path, cleanup_exc
                        )
                raise
        return target

    def load(self, path: str | Path | None = None) -> bool:
        """Load adapter weights and metadata from a ``.npz`` checkpoint if present."""
        target = resolve_adapter_path(path)
        if not target.is_file():
            return False
        try:
            with np.load(target, allow_pickle=False) as data:
                w1 = np.asarray(data["w1"], dtype=np.float64)
                b1 = np.asarray(data["b1"], dtype=np.float64)
                w2 = np.asarray(data["w2"], dtype=np.float64)
                b2 = np.asarray(data["b2"], dtype=np.float64)
                expected_shapes = (
                    w1.shape == (self.in_dim, self.hidden_dim)
                    and b1.shape == (self.hidden_dim,)
                    and w2.shape == (self.hidden_dim, 1)
                    and b2.shape == (1,)
                )
                if not expected_shapes:
                    logger.warning(
                        "Ignoring neural adapter checkpoint with mismatched shape: %s", target
                    )
                    return False
                if not (
                    np.all(np.isfinite(w1))
                    and np.all(np.isfinite(b1))
                    and np.all(np.isfinite(w2))
                    and np.all(np.isfinite(b2))
                ):
                    logger.warning(
                        "Ignoring neural adapter checkpoint with non-finite weights: %s", target
                    )
                    return False
                trained_steps = int(data["trained_steps"][0]) if "trained_steps" in data else 0
                last_loss = float(data["last_loss_after"][0]) if "last_loss_after" in data else 0.0
                last_brier = (
                    float(data["last_brier_after"][0]) if "last_brier_after" in data else 0.0
                )
                last_samples = (
                    int(data["last_samples_used"][0]) if "last_samples_used" in data else 0
                )
        except (OSError, ValueError, KeyError, EOFError) as exc:
            logger.warning("Failed to load neural adapter checkpoint %s: %s", target, exc)
            return False

        with self._lock:
            self._w1 = w1.copy()
            self._b1 = b1.copy()
            self._w2 = w2.copy()
            self._b2 = b2.copy()
            self._trained_steps = max(0, trained_steps)
            self._last_loss_after = last_loss if math.isfinite(last_loss) else 0.0
            self._last_brier_after = last_brier if math.isfinite(last_brier) else 0.0
            self._last_samples_used = max(0, last_samples)
        return True

    def summary(self, adapter_path: str | Path | None = None) -> dict[str, Any]:
        """Return compact telemetry summary for ``GET /v1/worldmodel/calibration``."""
        resolved = resolve_adapter_path(adapter_path)
        with self._lock:
            return {
                "trained_steps": self._trained_steps,
                "weight_norm": round(self._weight_norm_locked(), 6),
                "last_loss_after": round(self._last_loss_after, 6),
                "last_brier_after": round(self._last_brier_after, 6),
                "last_samples_used": self._last_samples_used,
                "in_dim": self.in_dim,
                "hidden_dim": self.hidden_dim,
                "active": self._trained_steps > 0,
                "adapter_path": str(resolved),
            }
