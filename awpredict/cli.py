"""Command line over awpredict: world-model engines and the contracts they satisfy.

  engines   which engines can actually construct here, and why not if they cannot
  conforms  does a class satisfy WorldModel, EnvironmentAdapter or
            GenerativeWorldModel, and what is missing
  viz       see what an engine imagines: dream filmstrip/heatmap + error vs copy-last

--json for machine-readable output.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import List

from . import contracts

_PROTOCOLS = {
    "WorldModel": contracts.WorldModel,
    "EnvironmentAdapter": contracts.EnvironmentAdapter,
    "GenerativeWorldModel": contracts.GenerativeWorldModel,
}


def cmd_engines(args) -> int:
    """Report per engine, and say WHICH kind of unusable.

    Import failure, a raising gate, and a feature switch that is simply off need
    three different fixes. lewm's enabled() is the last of those -- an
    ARC_WORLD_ENGINE env gate, default off -- so calling it 'dependencies
    missing' sends someone to install what they already have.
    """
    rows = []
    for name, mod in (
        ("lewm", "awpredict.core.lewm"),
        ("mlp", "awpredict.core.mlp"),
        ("concept", "awpredict.core.concept"),
    ):
        try:
            m = importlib.import_module(mod)
        except Exception as exc:
            rows.append(
                {
                    "engine": name,
                    "usable": False,
                    "reason": f"import failed: {type(exc).__name__}: {exc}",
                }
            )
            continue
        enabled = getattr(m, "enabled", None)
        if enabled is None:
            rows.append({"engine": name, "usable": True, "reason": "imports"})
            continue
        try:
            ok = bool(enabled())
        except Exception as exc:
            rows.append(
                {
                    "engine": name,
                    "usable": False,
                    "reason": f"enabled() raised: {type(exc).__name__}",
                }
            )
            continue
        gate = getattr(m, "_ENGINE_ENV", "ARC_WORLD_ENGINE")
        rows.append(
            {"engine": name, "usable": ok, "reason": "ready" if ok else f"gated off: set {gate}=1"}
        )

    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            print(f"  {'ok  ' if r['usable'] else 'FAIL'} {r['engine']:<6} {r['reason']}")
    return 0 if any(r["usable"] for r in rows) else 1


def cmd_conforms(args) -> int:
    proto = _PROTOCOLS[args.protocol]
    module_name = args.module
    attr_name = args.name
    if getattr(args, "target", None):
        mod, sep, cls_name = str(args.target).partition(":")
        if not sep or not mod or not cls_name:
            print(
                f"conforms target must be 'package.module:ClassName', got {args.target!r}",
                file=sys.stderr,
            )
            return 2
        module_name = module_name or mod
        attr_name = attr_name or cls_name
    if not module_name or not attr_name:
        print(
            "conforms requires --module and --name (or positional module:ClassName)",
            file=sys.stderr,
        )
        return 2
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        print(f"cannot import {module_name}: {type(exc).__name__}: {exc}")
        return 2
    obj = getattr(mod, attr_name, None)
    if obj is None:
        print(f"{module_name} has no {attr_name!r}")
        return 2

    missing: List[str] = contracts.conforms(obj, proto)
    if args.json:
        print(
            json.dumps(
                {
                    "module": module_name,
                    "name": attr_name,
                    "protocol": args.protocol,
                    "missing": missing,
                    "conforms": not missing,
                },
                indent=2,
            )
        )
    elif missing:
        print(f"{attr_name} does NOT satisfy {args.protocol}; missing: {', '.join(missing)}")
    else:
        print(f"{attr_name} satisfies {args.protocol}")
    return 0 if not missing else 1


def _parse_horizons(spec: str) -> tuple[int, ...]:
    vals = []
    for part in str(spec).split(","):
        s = part.strip()
        if s:
            vals.append(int(s))
    return tuple(vals) if vals else (1, 5, 10, 20)


def cmd_viz(args) -> int:
    """Write a dream-visualizer HTML page.

    Exit 0 written, 1 the engine produced no rollout (nothing worth a page),
    2 could not run (torch/numpy missing, no data source) -- never 0 on nothing.
    """
    if not args.demo and not args.input:
        print("viz: pass --demo --engine <name> or --input <trajectory.json>")
        return 2
    if args.demo and not args.engine:
        print("viz: --demo requires --engine {lewm,mlp,concept}")
        return 2
    try:
        from . import viz, viz_demo
    except ImportError as exc:
        print(f"viz: cannot import the visualizer: {exc}")
        return 2

    if args.input:
        try:
            data = viz.load_trajectories(args.input)
            horizons = _parse_horizons(args.horizons)
            report = viz.trajectory_report(
                data,
                steps=args.steps,
                horizons=horizons,
                voe=bool(args.voe),
            )
        except (OSError, ValueError, json.JSONDecodeError, viz.VizUnavailableError) as exc:
            print(f"viz: cannot load {args.input}: {exc}")
            return 2
        default_out = str(Path(args.input).with_suffix(".html"))
    else:
        steps = int(args.steps if args.steps is not None else 6)
        try:
            model, obs, acts, meta = viz_demo.DEMOS[args.engine](steps=steps)
            report = viz.dream_report(model, obs, acts, steps=steps)
        except viz.VizUnavailableError as exc:
            print(f"viz: cannot run the {args.engine} demo: {exc}")
            return 2
        report["meta"] = meta
        default_out = f"awpredict-dream-{args.engine}.html"

    log_stream = sys.stderr if args.json else sys.stdout
    for name in ("one_step", "rollout"):
        b = report[name]
        print(
            f"  {name:<9} model {_num(b['model_mean'])}  copy-last "
            f"{_num(b['copy_last_mean'])}  "
            f"{'beats' if b['beats_copy_last'] else 'does NOT beat'} copy-last",
            file=log_stream,
        )
    if not report["ok"]:
        label = args.engine or args.input
        print(f"viz: {label} produced no rollout: {report['reason']}", file=log_stream)
        return 1
    out = Path(args.out or default_out)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(viz.render_html(report), encoding="utf-8")
    except OSError as exc:
        print(f"viz: cannot write {out}: {exc}", file=log_stream)
        return 2
    if args.json:
        payload = {
            "out": str(out),
            "ok": True,
            "one_step": report["one_step"],
            "rollout": report["rollout"],
            "pixel": report["pixel"],
        }
        if report.get("horizons"):
            payload["horizons"] = report["horizons"]
        if report.get("voe_summary"):
            payload["voe_summary"] = report["voe_summary"]
        print(json.dumps(payload, indent=2))
    else:
        print(f"wrote {out.resolve()}")
    return 0


def _num(x) -> str:
    return "n/a" if x is None else f"{x:.4g}"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="awpredict", description=__doc__.split("\n\n")[0])
    ap.add_argument("--json", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_e = sub.add_parser("engines", help="which world-model engines are usable here")
    p_e.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    p_c = sub.add_parser("conforms", help="does a class satisfy a protocol")
    p_c.add_argument("target", nargs="?", default=None, help="optional module:ClassName spec")
    p_c.add_argument("--module", default=None, help="importable module path")
    p_c.add_argument("--name", default=None, help="class or object in that module")
    p_c.add_argument("--protocol", choices=sorted(_PROTOCOLS), default="WorldModel")
    p_c.add_argument("--json", action="store_true", default=argparse.SUPPRESS)

    p_v = sub.add_parser("viz", help="render what an engine imagines (HTML)")
    p_v.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    p_v.add_argument("--engine", required=False, choices=["lewm", "mlp", "concept"])
    p_v.add_argument(
        "--demo",
        action="store_true",
        help="train briefly on a synthetic world, then dream along it",
    )
    p_v.add_argument(
        "--input",
        "--trajectory",
        dest="input",
        help="saved trajectory JSON/JSONL or eval report path",
    )
    p_v.add_argument(
        "--voe", action="store_true", help="include VoE surprise and online LR curve when present"
    )
    p_v.add_argument(
        "--horizons",
        default="1,5,10,20",
        help="comma-separated rollout horizons for summary tables",
    )
    p_v.add_argument("--out", help="HTML path (default awpredict-dream-<engine>.html)")
    p_v.add_argument(
        "--steps",
        type=int,
        default=None,
        help="imagined steps (default 6 for --demo, all for --input)",
    )
    return ap


def main(argv: "list[str] | None" = None) -> int:
    # GENERATED doctor intercept (gen_aw_doctor.py) -- do not edit
    _dv = locals().get("argv")
    if (_dv if _dv is not None else __import__("sys").argv[1:])[:1] == ["doctor"]:
        from ._doctor import report

        return report()
    # GENERATED repo-state intercept (gen_aw_doctor.py) -- do not edit
    _sv = locals().get("argv")
    _sv_args = _sv if _sv is not None else __import__("sys").argv[1:]
    if "--repo-state" in _sv_args or os.environ.get("AW_REPO_STATE", "").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
    ):
        try:
            from awgit import state as _aw_state
        except Exception:
            _aw_state = None
        if _aw_state is not None and _aw_state.cli_banner(_sv_args):
            return 0
    args = build_parser().parse_args(argv)
    if not args.cmd:
        build_parser().print_help()
        return 2
    return {"engines": cmd_engines, "conforms": cmd_conforms, "viz": cmd_viz}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
