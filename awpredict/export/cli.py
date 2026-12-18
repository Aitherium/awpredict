"""CLI for ``python -m awpredict.export`` (ONNX export, TRT build, AWWM pack/inspect)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .awwm import (
    ARCH_NAME_TO_ID,
    AWWM_FLAG_FP16,
    AWWM_FLAG_RESIDUAL_Z,
    build_export_manifest,
    pack_awwm_bundle,
    read_awwm_header,
    validate_export_manifest,
    write_export_manifest,
)


def _cmd_inspect(path: str | Path) -> int:
    hdr = read_awwm_header(path)
    print(json.dumps(hdr, indent=2))
    return 0


def _cmd_pack(args: argparse.Namespace) -> int:
    tr_bytes = Path(args.transition_engine).read_bytes()
    enc_bytes = Path(args.encoder_engine).read_bytes() if args.encoder_engine else b""
    flags = AWWM_FLAG_RESIDUAL_Z if args.residual_z else 0
    if args.fp16_io:
        flags |= AWWM_FLAG_FP16
    arch_id = ARCH_NAME_TO_ID[args.arch]
    res = pack_awwm_bundle(
        args.plan,
        transition_bytes=tr_bytes,
        encoder_bytes=enc_bytes,
        max_batch=args.max_batch,
        latent_dim=args.latent_dim,
        action_dim=args.action_dim,
        max_horizon=args.max_horizon,
        arch_flags=arch_id,
        flags=flags,
        gamma=args.gamma,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        latent_clip=args.latent_clip,
    )
    if args.manifest:
        manifest = build_export_manifest(
            latent_dim=args.latent_dim,
            action_dim=args.action_dim,
            max_batch=args.max_batch,
            max_horizon=args.max_horizon,
            arch=args.arch,
            flags=flags,
            latent_clip=args.latent_clip,
            gamma=args.gamma,
            sigma_min=args.sigma_min,
            sigma_max=args.sigma_max,
            sha256=res["sha256"],
            awwm_header=read_awwm_header(args.plan),
            artifacts={"plan_path": str(args.plan)},
        )
        write_export_manifest(args.manifest, manifest)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from .lewm_onnx import export_lewm_checkpoint

    res = export_lewm_checkpoint(
        args.ckpt,
        args.out_dir,
        plan_path=args.plan,
        manifest_path=args.manifest,
        latent_mode=args.latent_mode,
        proj_dim=args.proj_dim,
        max_batch=args.max_batch,
        max_horizon=args.max_horizon,
        latent_clip=args.latent_clip,
        gamma=args.gamma,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        fp16=not args.no_fp16,
        build_trt=bool(args.build_trt),
        trtexec_bin=args.trtexec,
        trt_lib_dir=args.trt_lib_dir,
        verify_ort=not args.no_verify_ort,
        opset_version=args.opset,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_validate_manifest(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    errs = validate_export_manifest(
        data,
        min_batch=args.min_batch,
        min_horizon=args.min_horizon,
        require_sha256=not args.no_require_sha256,
    )
    print(json.dumps({"ok": not errs, "errors": errs}, indent=2))
    return 0 if not errs else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m awpredict.export",
        description="Export LeWorldModel checkpoints to ONNX / TensorRT AWWM v1 bundles.",
    )
    ap.add_argument("--inspect", metavar="PLAN", help="Inspect an AWWM .plan header as JSON")
    sub = ap.add_subparsers(dest="cmd")

    p_ins = sub.add_parser("inspect", help="Inspect an AWWM .plan header as JSON")
    p_ins.add_argument("plan", help="Path to AWWM .plan file")

    p_exp = sub.add_parser("export", help="Export a lewm.ckpt to ONNX (+ optional TRT .plan)")
    p_exp.add_argument("--ckpt", required=True, help="Input lewm-v3 checkpoint path")
    p_exp.add_argument("--out-dir", required=True, help="Portable artifact output directory")
    p_exp.add_argument("--plan", help="Output AWWM .plan path (used with --build-trt)")
    p_exp.add_argument("--manifest", help="Output export manifest JSON path")
    p_exp.add_argument(
        "--latent-mode", choices=["exact", "projected", "projected_mlp"], default="exact"
    )
    p_exp.add_argument("--proj-dim", type=int, default=256)
    p_exp.add_argument("--max-batch", type=int, default=1024)
    p_exp.add_argument("--max-horizon", type=int, default=20)
    p_exp.add_argument(
        "--latent-clip",
        type=float,
        default=None,
        help="Latent clip bound (default: 0.0 for projected/projected_mlp, 20.0 for exact)",
    )
    p_exp.add_argument("--gamma", type=float, default=0.99)
    p_exp.add_argument("--sigma-min", type=float, default=1e-4)
    p_exp.add_argument("--sigma-max", type=float, default=10.0)
    p_exp.add_argument("--no-fp16", action="store_true", help="Disable --fp16 in trtexec")
    p_exp.add_argument(
        "--build-trt", action="store_true", help="Compile TensorRT engine via trtexec"
    )
    p_exp.add_argument("--trtexec", default="/opt/awzeal/bin/trtexec")
    p_exp.add_argument("--trt-lib-dir", default="/opt/awzeal/trtlibs/tensorrt_libs")
    p_exp.add_argument("--no-verify-ort", action="store_true")
    p_exp.add_argument("--opset", type=int, default=17)

    p_pack = sub.add_parser("pack", help="Pack TensorRT .engine into an AWWM v1 .plan bundle")
    p_pack.add_argument("--transition-engine", required=True)
    p_pack.add_argument("--encoder-engine", default="")
    p_pack.add_argument("--plan", required=True)
    p_pack.add_argument("--manifest", default="")
    p_pack.add_argument("--max-batch", type=int, default=1024)
    p_pack.add_argument("--latent-dim", type=int, required=True)
    p_pack.add_argument("--action-dim", type=int, default=25)
    p_pack.add_argument("--max-horizon", type=int, default=20)
    p_pack.add_argument("--arch", choices=sorted(ARCH_NAME_TO_ID), default="jepa")
    p_pack.add_argument("--no-residual-z", dest="residual_z", action="store_false")
    p_pack.add_argument("--fp16-io", action="store_true")
    p_pack.add_argument("--gamma", type=float, default=0.99)
    p_pack.add_argument("--sigma-min", type=float, default=1e-4)
    p_pack.add_argument("--sigma-max", type=float, default=10.0)
    p_pack.add_argument("--latent-clip", type=float, default=20.0)

    p_val = sub.add_parser("validate-manifest", help="Validate an export manifest JSON file")
    p_val.add_argument("manifest", help="Path to manifest JSON")
    p_val.add_argument("--min-batch", type=int, default=1024)
    p_val.add_argument("--min-horizon", type=int, default=20)
    p_val.add_argument("--no-require-sha256", action="store_true")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.inspect:
        return _cmd_inspect(args.inspect)
    if args.cmd == "inspect":
        return _cmd_inspect(args.plan)
    if args.cmd == "pack":
        return _cmd_pack(args)
    if args.cmd == "export":
        return _cmd_export(args)
    if args.cmd == "validate-manifest":
        return _cmd_validate_manifest(args)
    ap.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
