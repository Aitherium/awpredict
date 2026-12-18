"""Federated Neural Dream Averaging (``FedAvg``) across AitherMesh peers.

Pure-NumPy, 0 MiB GPU VRAM weight serialization, SHA-256 integrity validation,
and step-weighted Federated Averaging for :class:`awpredict.dream_trainer.NeuralResidualAdapter`.
"""

from __future__ import annotations

import base64
import binascii
import concurrent.futures
import hashlib
import hmac
import io
import json
import logging
import math
import os
import re
import socket
import ssl
import struct
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from awpredict.dream_trainer import NeuralResidualAdapter

logger = logging.getLogger("awpredict.federation")

FEDAVG_FORMAT = "awpredict.fedavg.npz.v1"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_MAX_NPZ_B64_CHARS = 16 * 1024 * 1024
_MAX_NPZ_BYTES = 12 * 1024 * 1024


@dataclass(frozen=True)
class _ValidatedPeer:
    node_id: str
    trained_steps: int
    weight: float
    weights_sha256: str
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray


def compute_weights_sha256(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> str:
    """Compute a deterministic SHA-256 hex digest over ``(W1, b1, W2, b2)`` and their shapes."""
    w1_c = np.ascontiguousarray(w1, dtype="<f8")
    b1_c = np.ascontiguousarray(b1, dtype="<f8")
    w2_c = np.ascontiguousarray(w2, dtype="<f8")
    b2_c = np.ascontiguousarray(b2, dtype="<f8")
    hasher = hashlib.sha256()
    hasher.update(
        struct.pack(
            "<IIIIII",
            w1_c.shape[0],
            w1_c.shape[1],
            b1_c.shape[0],
            w2_c.shape[0],
            w2_c.shape[1],
            b2_c.shape[0],
        )
    )
    hasher.update(w1_c.tobytes())
    hasher.update(b1_c.tobytes())
    hasher.update(w2_c.tobytes())
    hasher.update(b2_c.tobytes())
    return hasher.hexdigest()


def resolve_node_id(explicit: str = "") -> str:
    """Resolve the canonical AitherMesh node identifier for federated weight exchange."""
    cleaned = str(explicit or "").strip()
    if cleaned:
        return cleaned
    env_id = (os.environ.get("AITHER_NODE_ID") or "").strip()
    if env_id:
        return env_id
    return socket.gethostname().strip() or "aither-node"


def export_adapter_payload(
    adapter: NeuralResidualAdapter,
    *,
    node_id: str = "",
) -> dict[str, Any]:
    """Serialize ``NeuralResidualAdapter`` weights into a SHA-256-verified JSON payload."""
    with adapter._lock:
        w1 = adapter._w1.astype(np.float64, copy=True)
        b1 = adapter._b1.astype(np.float64, copy=True)
        w2 = adapter._w2.astype(np.float64, copy=True)
        b2 = adapter._b2.astype(np.float64, copy=True)
        trained_steps = int(adapter._trained_steps)
        in_dim = int(adapter.in_dim)
        hidden_dim = int(adapter.hidden_dim)
        weight_norm = float(adapter._weight_norm_locked())

    sha256_hex = compute_weights_sha256(w1, b1, w2, b2)
    buf = io.BytesIO()
    np.savez_compressed(buf, W1=w1, b1=b1, W2=w2, b2=b2)
    npz_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "ok": True,
        "format": FEDAVG_FORMAT,
        "node_id": resolve_node_id(node_id),
        "in_dim": in_dim,
        "hidden_dim": hidden_dim,
        "trained_steps": trained_steps,
        "weight_norm": round(weight_norm, 6),
        "weights_sha256": sha256_hex,
        "weights_npz_b64": npz_b64,
        "exported_at": round(time.time(), 3),
    }


def _extract_array(container: Any, primary: str, fallback: str) -> np.ndarray | None:
    if primary in container:
        return np.asarray(container[primary], dtype=np.float64)
    if fallback in container:
        return np.asarray(container[fallback], dtype=np.float64)
    return None


def _decode_weights_from_payload(
    payload: dict[str, Any],
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None, str | None]:
    raw_b64 = payload.get("weights_npz_b64")
    if isinstance(raw_b64, str) and raw_b64.strip():
        stripped = raw_b64.strip()
        if len(stripped) > _MAX_NPZ_B64_CHARS:
            return None, "weights_npz_b64_exceeds_max_size"
        try:
            raw_bytes = base64.b64decode(stripped, validate=True)
        except (ValueError, binascii.Error):
            return None, "invalid_base64_weights"
        if len(raw_bytes) > _MAX_NPZ_BYTES:
            return None, "weights_npz_exceeds_max_size"
        try:
            with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as data:
                w1 = _extract_array(data, "W1", "w1")
                b1 = _extract_array(data, "b1", "B1")
                w2 = _extract_array(data, "W2", "w2")
                b2 = _extract_array(data, "b2", "B2")
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return None, "invalid_npz_archive"
        if w1 is None or b1 is None or w2 is None or b2 is None:
            return None, "missing_weight_tensors"
        return (w1, b1, w2, b2), None

    raw_weights = payload.get("weights")
    if isinstance(raw_weights, dict):
        try:
            w1 = _extract_array(raw_weights, "W1", "w1")
            b1 = _extract_array(raw_weights, "b1", "B1")
            w2 = _extract_array(raw_weights, "W2", "w2")
            b2 = _extract_array(raw_weights, "b2", "B2")
        except (TypeError, ValueError):
            return None, "invalid_float_list_weights"
        if w1 is None or b1 is None or w2 is None or b2 is None:
            return None, "missing_weight_tensors"
        return (w1, b1, w2, b2), None

    return None, "missing_weights_payload"


def _validate_peer_payload(
    payload: Any,
    *,
    expected_in_dim: int,
    expected_hidden_dim: int,
    index: int,
) -> tuple[_ValidatedPeer | None, dict[str, Any] | None]:
    fallback_id = f"peer-{index}"
    if not isinstance(payload, dict):
        return None, {"node_id": fallback_id, "reason": "payload_not_object"}

    node_id = str(payload.get("node_id") or fallback_id).strip() or fallback_id

    raw_sha = payload.get("weights_sha256")
    if not isinstance(raw_sha, str) or not _SHA256_RE.match(raw_sha.strip()):
        return None, {"node_id": node_id, "reason": "missing_or_invalid_weights_sha256"}
    expected_sha = raw_sha.strip().lower()

    raw_in_dim = payload.get("in_dim")
    raw_hidden_dim = payload.get("hidden_dim")
    if (
        isinstance(raw_in_dim, bool)
        or not isinstance(raw_in_dim, int)
        or isinstance(raw_hidden_dim, bool)
        or not isinstance(raw_hidden_dim, int)
    ):
        return None, {"node_id": node_id, "reason": "missing_or_invalid_dimensions"}
    if raw_in_dim != expected_in_dim or raw_hidden_dim != expected_hidden_dim:
        return None, {
            "node_id": node_id,
            "reason": (
                f"dimension_mismatch: expected ({expected_in_dim}, {expected_hidden_dim}), "
                f"got ({raw_in_dim}, {raw_hidden_dim})"
            ),
        }

    raw_steps = payload.get("trained_steps", 0)
    if isinstance(raw_steps, bool) or not isinstance(raw_steps, int) or raw_steps < 0:
        return None, {"node_id": node_id, "reason": "invalid_trained_steps"}

    tensors, decode_err = _decode_weights_from_payload(payload)
    if decode_err is not None or tensors is None:
        return None, {"node_id": node_id, "reason": decode_err or "decode_failed"}
    w1, b1, w2, b2 = tensors

    if (
        w1.shape != (expected_in_dim, expected_hidden_dim)
        or b1.shape != (expected_hidden_dim,)
        or w2.shape != (expected_hidden_dim, 1)
        or b2.shape != (1,)
    ):
        return None, {"node_id": node_id, "reason": "tensor_shape_mismatch"}

    if not (
        np.all(np.isfinite(w1))
        and np.all(np.isfinite(b1))
        and np.all(np.isfinite(w2))
        and np.all(np.isfinite(b2))
    ):
        return None, {"node_id": node_id, "reason": "non_finite_weights"}

    actual_sha = compute_weights_sha256(w1, b1, w2, b2)
    if not hmac.compare_digest(actual_sha, expected_sha):
        return None, {"node_id": node_id, "reason": "weights_sha256_mismatch"}

    return (
        _ValidatedPeer(
            node_id=node_id,
            trained_steps=raw_steps,
            weight=float(max(1, raw_steps)),
            weights_sha256=actual_sha,
            w1=w1,
            b1=b1,
            w2=w2,
            b2=b2,
        ),
        None,
    )


def fedavg_merge_adapter(
    local_adapter: NeuralResidualAdapter,
    peer_payloads: list[dict[str, Any]],
    *,
    local_weight: float = 0.5,
) -> dict[str, Any]:
    """Merge validated peer adapters into ``local_adapter`` via weighted ``FedAvg``.

    Fail-closed on tampered ``weights_sha256``, dimension mismatches, or non-finite
    weights: rejected payloads are recorded in ``skipped_peers`` and never blended.
    If ``peer_payloads`` is non-empty and every peer fails validation, ``local_adapter``
    is left untouched and ``{"ok": False, ...}`` is returned.
    """
    if isinstance(local_weight, bool) or not isinstance(local_weight, (int, float)):
        raise ValueError("local_weight must be a finite float in [0.0, 1.0]")
    alpha = float(local_weight)
    if not math.isfinite(alpha) or not (0.0 <= alpha <= 1.0):
        raise ValueError("local_weight must be in [0.0, 1.0]")

    expected_in_dim = int(local_adapter.in_dim)
    expected_hidden_dim = int(local_adapter.hidden_dim)

    valid_peers: list[_ValidatedPeer] = []
    skipped_peers: list[dict[str, Any]] = []
    for idx, payload in enumerate(peer_payloads):
        peer, skip = _validate_peer_payload(
            payload,
            expected_in_dim=expected_in_dim,
            expected_hidden_dim=expected_hidden_dim,
            index=idx,
        )
        if skip is not None or peer is None:
            skipped_peers.append(skip or {"node_id": f"peer-{idx}", "reason": "validation_failed"})
        else:
            valid_peers.append(peer)

    with local_adapter._lock:
        norm_before = float(local_adapter._weight_norm_locked())
        steps_before = int(local_adapter._trained_steps)
        sha_before = compute_weights_sha256(
            local_adapter._w1,
            local_adapter._b1,
            local_adapter._w2,
            local_adapter._b2,
        )

        if not valid_peers:
            all_rejected = len(peer_payloads) > 0
            result: dict[str, Any] = {
                "ok": not all_rejected,
                "merged_peers": [],
                "skipped_peers": skipped_peers,
                "local_weight": round(alpha, 6),
                "trained_steps_before": steps_before,
                "trained_steps_after": steps_before,
                "weights_sha256_before": sha_before,
                "weights_sha256": sha_before,
                "weight_norm_before": round(norm_before, 6),
                "weight_norm_after": round(norm_before, 6),
            }
            if all_rejected:
                result["error"] = "all peer payloads failed integrity or shape validation"
            return result

        total_peer_weight = sum(p.weight for p in valid_peers)
        peer_w1 = np.zeros_like(local_adapter._w1, dtype=np.float64)
        peer_b1 = np.zeros_like(local_adapter._b1, dtype=np.float64)
        peer_w2 = np.zeros_like(local_adapter._w2, dtype=np.float64)
        peer_b2 = np.zeros_like(local_adapter._b2, dtype=np.float64)

        merged_peers: list[dict[str, Any]] = []
        weighted_peer_steps = 0.0
        for peer in valid_peers:
            frac = peer.weight / total_peer_weight
            peer_w1 += frac * peer.w1
            peer_b1 += frac * peer.b1
            peer_w2 += frac * peer.w2
            peer_b2 += frac * peer.b2
            weighted_peer_steps += frac * float(peer.trained_steps)
            merged_peers.append(
                {
                    "node_id": peer.node_id,
                    "trained_steps": peer.trained_steps,
                    "fedavg_weight": round((1.0 - alpha) * frac, 6),
                    "weights_sha256": peer.weights_sha256,
                }
            )

        peer_share = 1.0 - alpha
        local_adapter._w1 = (alpha * local_adapter._w1) + (peer_share * peer_w1)
        local_adapter._b1 = (alpha * local_adapter._b1) + (peer_share * peer_b1)
        local_adapter._w2 = (alpha * local_adapter._w2) + (peer_share * peer_w2)
        local_adapter._b2 = (alpha * local_adapter._b2) + (peer_share * peer_b2)

        blended_steps = int(
            round((alpha * float(steps_before)) + (peer_share * weighted_peer_steps))
        )
        if steps_before == 0 and any(p.trained_steps > 0 for p in valid_peers) and peer_share > 0.0:
            local_adapter._trained_steps = max(1, blended_steps)
        else:
            local_adapter._trained_steps = max(steps_before, blended_steps)

        norm_after = float(local_adapter._weight_norm_locked())
        steps_after = int(local_adapter._trained_steps)
        sha_after = compute_weights_sha256(
            local_adapter._w1,
            local_adapter._b1,
            local_adapter._w2,
            local_adapter._b2,
        )

    return {
        "ok": True,
        "merged_peers": merged_peers,
        "skipped_peers": skipped_peers,
        "local_weight": round(alpha, 6),
        "trained_steps_before": steps_before,
        "trained_steps_after": steps_after,
        "weights_sha256_before": sha_before,
        "weights_sha256": sha_after,
        "weight_norm_before": round(norm_before, 6),
        "weight_norm_after": round(norm_after, 6),
    }


def _ssl_context_for_url(url: str) -> ssl.SSLContext | None:
    if not url.lower().startswith("https://"):
        return None
    cafile = (
        os.environ.get("AITHER_INTERNAL_CA_FILE") or os.environ.get("SSL_CERT_FILE") or ""
    ).strip()
    if cafile and os.path.isfile(cafile):
        return ssl.create_default_context(cafile=cafile)
    return ssl.create_default_context()


def fetch_peer_weights(
    peer_url: str,
    *,
    timeout_s: float = 2.5,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Fetch ``GET {peer_url}/v1/worldmodel/weights`` with a bounded timeout."""
    base = str(peer_url or "").strip().rstrip("/")
    if not base:
        return None, {"peer_url": base, "reason": "empty_peer_url"}
    endpoint = f"{base}/v1/worldmodel/weights"
    headers = {"Accept": "application/json"}
    token = (os.environ.get("AITHER_WM_INTERNAL_TOKEN") or "").strip()
    if token:
        headers["X-WM-Token"] = token
    req = urllib.request.Request(endpoint, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(
            req,
            timeout=max(0.1, float(timeout_s)),
            context=_ssl_context_for_url(endpoint),
        ) as resp:
            raw = resp.read(_MAX_NPZ_B64_CHARS).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return None, {"peer_url": base, "reason": f"http_{exc.code}"}
    except (OSError, ValueError, urllib.error.URLError) as exc:
        return None, {"peer_url": base, "reason": f"fetch_error: {exc}"}

    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        logger.debug("Invalid JSON from peer %s: %s", endpoint, exc)
        return None, {"peer_url": base, "reason": "invalid_json_response"}
    if not isinstance(parsed, dict):
        return None, {"peer_url": base, "reason": "non_object_response"}
    return parsed, None


def fetch_peer_weights_batch(
    peer_urls: Sequence[str],
    *,
    timeout_s: float = 2.5,
    max_workers: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch weights from multiple AitherMesh peer URLs in parallel without stalling."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw_url in peer_urls:
        url = str(raw_url or "").strip().rstrip("/")
        if url and url not in seen:
            seen.add(url)
            cleaned.append(url)
    if not cleaned:
        return [], []

    workers = min(max(1, int(max_workers)), len(cleaned))
    results_by_url: dict[str, tuple[dict[str, Any] | None, dict[str, Any] | None]] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="awpredict-fed-fetch",
    ) as pool:
        future_map = {
            pool.submit(fetch_peer_weights, url, timeout_s=timeout_s): url for url in cleaned
        }
        for fut in concurrent.futures.as_completed(future_map):
            url = future_map[fut]
            try:
                results_by_url[url] = fut.result()
            except Exception as exc:
                logger.debug("Peer weights fetch crashed for %s: %s", url, exc)
                results_by_url[url] = (None, {"peer_url": url, "reason": f"fetch_error: {exc}"})

    payloads: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for url in cleaned:
        payload, err = results_by_url.get(url, (None, {"peer_url": url, "reason": "missing"}))
        if err is not None or payload is None:
            skipped.append(err or {"peer_url": url, "reason": "unreachable"})
        else:
            payloads.append(payload)
    return payloads, skipped
