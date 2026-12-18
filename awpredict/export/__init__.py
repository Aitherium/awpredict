"""AWWM binary bundle packing and LeWorldModel ONNX/TensorRT export helpers.

All heavy dependencies (torch, numpy, onnx, onnxruntime) are imported lazily
when export functions are invoked so importing ``awpredict.export`` stays fast
and dependency-light.
"""

from __future__ import annotations

import importlib
from typing import Any

_AWWM_NAMES = {
    "ARCH_NAMES",
    "ARCH_NAME_TO_ID",
    "AWWM_ARCH_DREAMER",
    "AWWM_ARCH_GENERIC",
    "AWWM_ARCH_JEPA",
    "AWWM_ARCH_RSSM",
    "AWWM_FLAG_FP16",
    "AWWM_FLAG_RESIDUAL_Z",
    "AWWM_HEADER_FMT",
    "AWWM_HEADER_SIZE",
    "AWWM_MAGIC",
    "AWWM_VERSION",
    "align128",
    "build_export_manifest",
    "pack_awwm_bundle",
    "read_awwm_header",
    "sha256_file",
    "validate_export_manifest",
    "write_export_manifest",
}

_ONNX_NAMES = {
    "ACTION_DIM",
    "ACTION_LAYOUT",
    "LeWMEncoderExportWrapper",
    "LeWMProjectedMLPWrapper",
    "LeWMTransitionExportWrapper",
    "distill_projected_dynamics",
    "evaluate_teacher_conditioning_scope",
    "build_trt_engine",
    "export_lewm_checkpoint",
    "export_lewm_onnx",
    "fit_svd_projection",
    "load_lewm_for_export",
    "pack_lewm_actions",
    "resolve_latent_clip",
    "verify_onnx_parity",
}

__all__ = sorted(_AWWM_NAMES | _ONNX_NAMES)


def __getattr__(name: str) -> Any:
    if name in _AWWM_NAMES:
        mod = importlib.import_module(".awwm", __name__)
        return getattr(mod, name)
    if name in _ONNX_NAMES:
        mod = importlib.import_module(".lewm_onnx", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
