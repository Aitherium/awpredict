"""Pure-stdlib ``AWWM`` v1 128-byte binary bundle packer, inspector, and manifest helper."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import struct
from pathlib import Path
from typing import Any

AWWM_MAGIC = 0x4D575741  # "AWWM" little-endian
AWWM_VERSION = 1
AWWM_HEADER_SIZE = 128
AWWM_HEADER_FMT = "<IIQQQQIIIIIIffff48s"

if struct.calcsize(AWWM_HEADER_FMT) != AWWM_HEADER_SIZE:  # pragma: no cover
    raise RuntimeError("AWWM_HEADER_FMT size mismatch")

AWWM_ARCH_GENERIC = 0
AWWM_ARCH_JEPA = 1
AWWM_ARCH_DREAMER = 2
AWWM_ARCH_RSSM = 3

AWWM_FLAG_FP16 = 1 << 0
AWWM_FLAG_RESIDUAL_Z = 1 << 1

ARCH_NAMES: dict[int, str] = {
    AWWM_ARCH_GENERIC: "generic",
    AWWM_ARCH_JEPA: "jepa",
    AWWM_ARCH_DREAMER: "dreamer",
    AWWM_ARCH_RSSM: "rssm",
}
ARCH_NAME_TO_ID: dict[str, int] = {v: k for k, v in ARCH_NAMES.items()}


def align128(n: int) -> int:
    """Round ``n`` up to the next 128-byte boundary."""
    return ((int(n) + 127) // 128) * 128


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def pack_awwm_bundle(
    out_path: str | Path,
    *,
    transition_bytes: bytes,
    encoder_bytes: bytes = b"",
    max_batch: int = 1024,
    latent_dim: int = 256,
    action_dim: int = 25,
    max_horizon: int = 20,
    arch_flags: int = AWWM_ARCH_JEPA,
    flags: int = AWWM_FLAG_RESIDUAL_Z,
    gamma: float = 0.99,
    sigma_min: float = 1e-4,
    sigma_max: float = 10.0,
    latent_clip: float = 20.0,
) -> dict[str, Any]:
    """Pack serialized TensorRT engine blob(s) into a 128-byte aligned ``AWWM`` v1 bundle."""
    if not transition_bytes:
        raise ValueError("transition_bytes must be non-empty")
    if max_batch <= 0 or latent_dim <= 0 or action_dim <= 0 or max_horizon <= 0:
        raise ValueError("max_batch, latent_dim, action_dim, and max_horizon must be positive")
    if not math.isfinite(float(gamma)) or not (0.0 < float(gamma) <= 1.0):
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")
    if (
        not math.isfinite(float(sigma_min))
        or not math.isfinite(float(sigma_max))
        or float(sigma_min) < 0.0
        or float(sigma_max) <= float(sigma_min)
    ):
        raise ValueError(f"invalid sigma bounds: sigma_min={sigma_min}, sigma_max={sigma_max}")
    if not math.isfinite(float(latent_clip)) or float(latent_clip) < 0.0:
        raise ValueError(f"latent_clip must be >= 0, got {latent_clip}")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWWM_HEADER_SIZE
    enc_off = 0
    enc_sz = len(encoder_bytes)
    if enc_sz > 0:
        enc_off = align128(cur)
        cur = enc_off + enc_sz

    tr_off = align128(cur)
    tr_sz = len(transition_bytes)
    total_sz = tr_off + tr_sz

    hdr = struct.pack(
        AWWM_HEADER_FMT,
        AWWM_MAGIC,
        AWWM_VERSION,
        enc_off,
        enc_sz,
        tr_off,
        tr_sz,
        int(max_batch),
        int(latent_dim),
        int(action_dim),
        int(max_horizon),
        int(arch_flags),
        int(flags),
        float(gamma),
        float(sigma_min),
        float(sigma_max),
        float(latent_clip),
        b"\x00" * 48,
    )
    if len(hdr) != AWWM_HEADER_SIZE:  # pragma: no cover
        raise RuntimeError(f"unexpected header length {len(hdr)}")

    tmp = out_p.with_name(out_p.name + f".tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as fh:
            fh.write(hdr)
            pos = AWWM_HEADER_SIZE
            if enc_sz > 0:
                if enc_off > pos:
                    fh.write(b"\x00" * (enc_off - pos))
                    pos = enc_off
                fh.write(encoder_bytes)
                pos += enc_sz
            if tr_off > pos:
                fh.write(b"\x00" * (tr_off - pos))
                pos = tr_off
            fh.write(transition_bytes)
            pos += tr_sz
            if pos != total_sz:  # pragma: no cover
                raise RuntimeError(f"size accounting mismatch: {pos} != {total_sz}")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out_p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError as exc:
                logging.getLogger(__name__).debug("awwm tmp unlink skipped: %s", exc)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "sha256": sha256_file(out_p),
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "transition_offset": tr_off,
        "transition_size": tr_sz,
        "max_batch": int(max_batch),
        "latent_dim": int(latent_dim),
        "action_dim": int(action_dim),
        "max_horizon": int(max_horizon),
        "arch_flags": int(arch_flags),
        "arch": ARCH_NAMES.get(int(arch_flags), f"arch_{arch_flags}"),
        "flags": int(flags),
        "fp16": bool(int(flags) & AWWM_FLAG_FP16),
        "residual_z": bool(int(flags) & AWWM_FLAG_RESIDUAL_Z),
        "gamma": float(gamma),
        "sigma_min": float(sigma_min),
        "sigma_max": float(sigma_max),
        "latent_clip": float(latent_clip),
    }


def read_awwm_header(path: str | Path) -> dict[str, Any]:
    """Read and validate the 128-byte ``AWWM`` v1 header and payload offsets."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"AWWM bundle not found: {p}")
    file_size = p.stat().st_size
    with open(p, "rb") as fh:
        raw = fh.read(AWWM_HEADER_SIZE)
    if len(raw) < AWWM_HEADER_SIZE:
        raise ValueError(f"AWWM file too short ({len(raw)} bytes): {p}")

    (
        magic,
        version,
        enc_off,
        enc_sz,
        tr_off,
        tr_sz,
        max_batch,
        latent_dim,
        action_dim,
        max_horizon,
        arch_flags,
        flags,
        gamma,
        sigma_min,
        sigma_max,
        latent_clip,
        _reserved,
    ) = struct.unpack(AWWM_HEADER_FMT, raw)

    if magic != AWWM_MAGIC:
        raise ValueError(f"Invalid AWWM magic 0x{magic:08x} (expected 0x{AWWM_MAGIC:08x})")
    if version != AWWM_VERSION:
        raise ValueError(f"Unsupported AWWM version {version} (expected {AWWM_VERSION})")
    if tr_sz <= 0:
        raise ValueError("AWWM transition_size must be > 0")
    if tr_off % 128 != 0:
        raise ValueError(f"AWWM transition_offset {tr_off} is not 128-byte aligned")
    if tr_off + tr_sz > file_size:
        raise ValueError(
            f"AWWM transition blob ({tr_off} + {tr_sz}) exceeds file_size ({file_size})"
        )
    if enc_sz > 0:
        if enc_off % 128 != 0:
            raise ValueError(f"AWWM encoder_offset {enc_off} is not 128-byte aligned")
        if enc_off + enc_sz > tr_off:
            raise ValueError(
                f"AWWM encoder blob ({enc_off} + {enc_sz}) overlaps transition ({tr_off})"
            )
    if max_batch <= 0 or latent_dim <= 0 or action_dim <= 0 or max_horizon <= 0:
        raise ValueError(
            "AWWM header max_batch, latent_dim, action_dim, and max_horizon must be positive"
        )
    if not math.isfinite(float(gamma)) or not (0.0 < float(gamma) <= 1.0):
        raise ValueError(f"AWWM header gamma must be in (0, 1], got {gamma}")
    if (
        not math.isfinite(float(sigma_min))
        or not math.isfinite(float(sigma_max))
        or float(sigma_min) < 0.0
        or float(sigma_max) <= float(sigma_min)
    ):
        raise ValueError(
            f"AWWM header invalid sigma bounds: sigma_min={sigma_min}, sigma_max={sigma_max}"
        )
    if not math.isfinite(float(latent_clip)) or float(latent_clip) < 0.0:
        raise ValueError(f"AWWM header latent_clip must be >= 0, got {latent_clip}")

    return {
        "magic": int(magic),
        "magic_hex": f"0x{magic:08x}",
        "version": int(version),
        "encoder_offset": int(enc_off),
        "encoder_size": int(enc_sz),
        "transition_offset": int(tr_off),
        "transition_size": int(tr_sz),
        "max_batch": int(max_batch),
        "latent_dim": int(latent_dim),
        "action_dim": int(action_dim),
        "max_horizon": int(max_horizon),
        "arch_flags": int(arch_flags),
        "arch": ARCH_NAMES.get(int(arch_flags), f"arch_{arch_flags}"),
        "flags": int(flags),
        "fp16": bool(int(flags) & AWWM_FLAG_FP16),
        "residual_z": bool(int(flags) & AWWM_FLAG_RESIDUAL_Z),
        "gamma": float(gamma),
        "sigma_min": float(sigma_min),
        "sigma_max": float(sigma_max),
        "latent_clip": float(latent_clip),
        "file_size": int(file_size),
    }


def build_export_manifest(
    *,
    latent_dim: int,
    action_dim: int,
    max_batch: int,
    max_horizon: int,
    arch: str = "jepa",
    flags: int = AWWM_FLAG_RESIDUAL_Z,
    latent_clip: float = 20.0,
    gamma: float = 0.99,
    sigma_min: float = 1e-4,
    sigma_max: float = 10.0,
    action_layout: dict[str, Any] | None = None,
    latent_projection_bridge: dict[str, Any] | None = None,
    reward_head: dict[str, Any] | None = None,
    uncertainty_head: dict[str, Any] | None = None,
    sha256: str = "",
    source_checkpoint: dict[str, Any] | None = None,
    awwm_header: dict[str, Any] | None = None,
    artifacts: dict[str, Any] | None = None,
    benchmarks: dict[str, Any] | None = None,
    teacher_conditioning_scope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct an ``awwm-manifest-v1`` metadata dictionary."""
    if action_layout is None:
        action_layout = {
            "onehot": [0, 7],
            "game_ctx": [7, 23],
            "click_xy_norm": [23, 25],
            "coord_free_sentinel": [-1.0, -1.0],
        }
    if latent_projection_bridge is None:
        latent_projection_bridge = {
            "mode": "exact",
            "raw_dim": int(latent_dim),
            "awwm_dim": int(latent_dim),
        }
    if reward_head is None:
        reward_head = {
            "type": "curiosity_plus_value",
            "novelty_w": 1.0,
            "change_w": 1.0,
            "value_w": 0.1,
        }
    if uncertainty_head is None:
        uncertainty_head = {
            "type": "idm_action_realizability",
            "formula": "inv_softplus(clamp(1 - sum(a_onehot * softmax(idm(delta_z))), 1e-3, 10.0))",
        }

    return {
        "format": "awwm-manifest-v1",
        "latent_dim": int(latent_dim),
        "action_dim": int(action_dim),
        "max_batch": int(max_batch),
        "max_horizon": int(max_horizon),
        "arch": str(arch),
        "flags": int(flags),
        "fp16": bool(int(flags) & AWWM_FLAG_FP16),
        "residual_z": bool(int(flags) & AWWM_FLAG_RESIDUAL_Z),
        "latent_clip": float(latent_clip),
        "gamma": float(gamma),
        "sigma_min": float(sigma_min),
        "sigma_max": float(sigma_max),
        "action_layout": action_layout,
        "latent_projection_bridge": latent_projection_bridge,
        "reward_head": reward_head,
        "uncertainty_head": uncertainty_head,
        "sha256": str(sha256),
        "source_checkpoint": source_checkpoint or {},
        "awwm_header": awwm_header or {},
        "artifacts": artifacts or {},
        "benchmarks": benchmarks or {},
        **(
            {"teacher_conditioning_scope": teacher_conditioning_scope}
            if teacher_conditioning_scope is not None
            else {}
        ),
    }


def validate_export_manifest(
    manifest: dict[str, Any],
    *,
    min_batch: int = 1024,
    min_horizon: int = 20,
    require_sha256: bool = True,
) -> list[str]:
    """Validate an export manifest dict and return a list of validation errors."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be a dict"]

    if manifest.get("format") != "awwm-manifest-v1":
        errors.append(f"unexpected format: {manifest.get('format')!r}")

    for key in ("latent_dim", "action_dim", "max_batch", "max_horizon"):
        val = manifest.get(key)
        if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
            errors.append(f"{key} must be a positive int, got {val!r}")

    mb = manifest.get("max_batch")
    if isinstance(mb, int) and not isinstance(mb, bool) and mb < min_batch:
        errors.append(f"max_batch={mb} < required {min_batch}")

    mh = manifest.get("max_horizon")
    if isinstance(mh, int) and not isinstance(mh, bool) and mh < min_horizon:
        errors.append(f"max_horizon={mh} < required {min_horizon}")

    arch = manifest.get("arch")
    if arch not in ARCH_NAME_TO_ID:
        errors.append(f"arch must be one of {sorted(ARCH_NAME_TO_ID)}, got {arch!r}")

    flags = manifest.get("flags")
    if not isinstance(flags, int) or isinstance(flags, bool) or flags < 0:
        errors.append(f"flags must be a non-negative int, got {flags!r}")

    lclip = manifest.get("latent_clip")
    if (
        not isinstance(lclip, (int, float))
        or isinstance(lclip, bool)
        or not math.isfinite(float(lclip))
        or lclip < 0
    ):
        errors.append(f"latent_clip must be >= 0, got {lclip!r}")

    for key in ("action_layout", "latent_projection_bridge", "reward_head", "uncertainty_head"):
        val = manifest.get(key)
        if not isinstance(val, dict) or not val:
            errors.append(f"{key} must be a non-empty dict")

    if require_sha256:
        digest = manifest.get("sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in digest)
        ):
            errors.append(f"sha256 must be a 64-hex string, got {digest!r}")

    return errors


def write_export_manifest(out_path: str | Path, manifest: dict[str, Any]) -> Path:
    """Atomically write ``manifest`` as formatted JSON to ``out_path``."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError as exc:
                logging.getLogger(__name__).debug("awwm tmp unlink skipped: %s", exc)
    return p
