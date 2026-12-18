"""Behavior and edge-case tests for awpredict.gauntlet_bundle."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import pytest
from awpredict import gauntlet_bundle as gb


def _sample_record(*, lr: Any = 0.001, human_baseline: Any = 12, rhae: Any = 0.5) -> Dict[str, Any]:
    return {
        "episode_id": "ep-sample-0",
        "world": "arc:ls20",
        "condition": "hybrid",
        "seed": 0,
        "steps": [
            {
                "t": 0,
                "obs": [[0, 1], [2, 3]],
                "action": "ACTION1",
                "next_obs": [[1, 0], [3, 2]],
                "reward": 0.0,
                "done": False,
                "z_t": [0.1, 0.2],
                "z_pred": [0.1, 0.2],
                "surprise": 0.05,
                "lr": lr,
            }
        ],
        "metrics": {
            "solved": False,
            "actions_taken": 1,
            "human_baseline": human_baseline,
            "rhae": rhae,
            "cloud_cost_usd": 0.0,
        },
    }


def test_gauntlet_bundle_import_defers_heavy_deps() -> None:
    """Importing awpredict.gauntlet_bundle must not import torch or numpy."""
    code = (
        "import json, sys, awpredict.gauntlet_bundle\n"
        "print(json.dumps({'torch': 'torch' in sys.modules, 'numpy': 'numpy' in sys.modules}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    flags = json.loads(proc.stdout.strip())
    assert flags == {"torch": False, "numpy": False}


def test_normalize_and_validate_trajectory_record() -> None:
    """Normalizer repairs missing lr/human_baseline/rhae while validator catches bad inputs."""
    raw = _sample_record(lr=None, human_baseline=None, rhae=None)
    raw["metrics"]["best_iou"] = 0.42
    norm = gb.normalize_trajectory_record(raw)
    gb.validate_trajectory_record(norm, require_zero_cloud_cost=True)
    assert norm["steps"][0]["lr"] > 0.0
    assert norm["metrics"]["human_baseline"] >= 1
    assert norm["metrics"]["rhae"] == pytest.approx(0.42)
    assert norm["metrics"]["cloud_cost_usd"] == 0.0

    bad_cost = _sample_record()
    bad_cost["metrics"]["cloud_cost_usd"] = 0.01
    with pytest.raises(ValueError, match="cloud_cost_usd"):
        gb.validate_trajectory_record(bad_cost, require_zero_cloud_cost=True)

    bad_nan = _sample_record()
    bad_nan["steps"][0]["surprise"] = float("nan")
    with pytest.raises(ValueError, match="surprise"):
        gb.validate_trajectory_record(bad_nan)


def test_clean_non_trajectory_jsonl_renames_ledgers_only(tmp_path: Path) -> None:
    """Eval-arc ledger .jsonl files are renamed while trajectory .jsonl files remain."""
    ledger = tmp_path / "condition_A.jsonl"
    ledger.write_text('{"game": "ls20", "policy": "curiosity"}\n', encoding="utf-8")
    valid = tmp_path / "valid_traj.jsonl"
    valid.write_text(json.dumps(_sample_record()) + "\n", encoding="utf-8")

    renamed = gb.clean_non_trajectory_jsonl(tmp_path)
    assert len(renamed) == 1
    assert not ledger.exists()
    assert (tmp_path / "condition_A.eval_ledger.ndjson").is_file()
    assert valid.is_file()


def test_build_and_validate_agentvs_payload() -> None:
    """Agentvs payload reflects local $0.00 jobs and rejects inconsistent counts."""
    m2_summary = {
        "shared_10_games_cap100": {
            "A_curiosity": {"games": 10, "games_with_a_level": ["lp85", "vc33"]},
            "B_llm_aitherzeal_35b": {"games": 10, "games_with_a_level": ["lp85", "r11l"]},
            "C_wm_plane1_1024": {"games": 10, "games_with_a_level": ["r11l", "vc33"]},
            "D_hybrid_llm_lewm_ttt": {"games": 10, "games_with_a_level": ["r11l", "vc33"]},
        },
        "solvable_6_games_cap400": {
            "D_hybrid_llm_lewm_ttt": {"games": 6, "games_with_a_level": ["lp85", "r11l", "vc33"]},
        },
    }
    payload = gb.build_agentvs_payload(m2_summary=m2_summary)
    assert payload["ok"] is True
    assert len(payload["jobs"]) == 8
    gb.validate_agentvs_payload(payload, require_zero_cloud_cost=True)

    bad = json.loads(json.dumps(payload))
    bad["jobs"][0]["passed"] = bad["jobs"][0]["done"] + 1
    with pytest.raises(ValueError, match="passed"):
        gb.validate_agentvs_payload(bad)


def test_validate_viz_html_rejects_external_scripts(tmp_path: Path) -> None:
    """Self-contained HTML passes while external script URLs are rejected."""
    good = tmp_path / "good.html"
    good.write_text(
        "<!doctype html><html><body><h1>Dream vs Reality</h1>"
        "<svg width='10' height='10'></svg></body></html>",
        encoding="utf-8",
    )
    gb.validate_viz_html(good)

    bad = tmp_path / "bad.html"
    bad.write_text(
        "<!doctype html><html><head><script src='https://cdn.example.com/a.js'></script></head>"
        "<body>Dream Reality <svg></svg></body></html>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="external"):
        gb.validate_viz_html(bad)


def test_benchmark_runner_ast_clean_and_byte_deterministic(tmp_path: Path) -> None:
    """Generated run_benchmark.py has zero banned literals and deterministic --seed 0 output."""
    src = gb.render_benchmark_runner_source()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            for parts in (("twine", "upload"), ("gh", "release"), ("wrangler", "deploy")):
                banned = " ".join(parts)
                assert banned not in low

    bundle_dir = tmp_path / "bundle"
    (bundle_dir / "model").mkdir(parents=True)
    (bundle_dir / "trajectories").mkdir()
    (bundle_dir / "viz").mkdir()
    (bundle_dir / "model" / "demo.plan").write_bytes(b"AWWM")
    (bundle_dir / "model" / "demo.manifest.json").write_text(
        '{"latent_dim": 256}', encoding="utf-8"
    )
    (bundle_dir / "model" / "enc.onnx").write_bytes(b"ONNX")
    (bundle_dir / "trajectories" / "traj.jsonl").write_text(
        json.dumps(_sample_record()) + "\n", encoding="utf-8"
    )
    (bundle_dir / "viz" / "dream.html").write_text(
        "<!doctype html><html><body>Dream Reality <svg></svg></body></html>",
        encoding="utf-8",
    )
    (bundle_dir / "agentvs_payload.json").write_text(
        json.dumps(gb.build_agentvs_payload()), encoding="utf-8"
    )
    runner = bundle_dir / "run_benchmark.py"
    runner.write_text(src, encoding="utf-8")

    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    for out_d in (out1, out2):
        proc = subprocess.run(
            [sys.executable, str(runner), "--quick", "--seed", "0", "--out", str(out_d)],
            cwd=bundle_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    r1 = (out1 / "gauntlet_benchmark_result.json").read_text(encoding="utf-8")
    r2 = (out2 / "gauntlet_benchmark_result.json").read_text(encoding="utf-8")
    assert r1 == r2
    parsed = json.loads(r1)
    assert parsed["contracts_and_rollout"]["mlp"]["conforms"] is True
    assert parsed["bundle"]["trajectory_records_valid"] == 1


def test_stage_gauntlet_bundle_in_tmp_path(tmp_path: Path) -> None:
    """stage_gauntlet_bundle assembles and validates a clean local staged directory."""
    repo_root = tmp_path / "repo"
    staging = repo_root / ".staging" / "4-proof-gauntlet"
    m2_dir = staging / "m2_receipts"
    m4_dir = staging / "m4_receipts"
    model_dir = tmp_path / "out-bonsai"
    port_dir = model_dir / "wm-jepa-portable"
    m3_dir = tmp_path / "m3_art"
    for d in (m2_dir, m4_dir, port_dir, m3_dir):
        d.mkdir(parents=True, exist_ok=True)

    (m2_dir / "condition_A.jsonl").write_text('{"game": "ls20"}\n', encoding="utf-8")
    (m2_dir / "m2_summary.json").write_text("{}", encoding="utf-8")
    (m2_dir / "condition_D_trajectories.json").write_text(
        json.dumps({"episodes": [{**_sample_record(), "episode_id": "r11l-s0-hybrid"}]}),
        encoding="utf-8",
    )
    (m4_dir / "f10_pusht_jepa.json").write_text(
        json.dumps({**_sample_record(lr=None, human_baseline=None, rhae=None), "world": "pusht"}),
        encoding="utf-8",
    )
    (m4_dir / "f11_env_enroll_summary.json").write_text(
        json.dumps({"persisted_keys": ["sandbox", "code"]}),
        encoding="utf-8",
    )
    (model_dir / "wm-jepa-sm120.plan").write_bytes(b"AWWM")
    (model_dir / "wm-jepa-sm120.manifest.json").write_text('{"latent_dim": 256}', encoding="utf-8")
    (port_dir / "encoder.onnx").write_bytes(b"ONNX")
    (m3_dir / "voe_counterfactual.json").write_text(
        json.dumps({"episodes": [_sample_record()], "voe_metrics": {"spike_detected": True}}),
        encoding="utf-8",
    )

    summary = gb.stage_gauntlet_bundle(
        repo_root=repo_root,
        staging_dir=staging,
        model_dir=model_dir,
        m3_dir=m3_dir,
        sign=False,
    )
    assert summary["ok"] is True
    assert not (m2_dir / "condition_A.jsonl").exists()
    assert (m2_dir / "condition_A.eval_ledger.ndjson").is_file()
    assert (staging / "trajectories" / "gauntlet_trajectories.jsonl").is_file()
    assert (staging / "agentvs_payload.json").is_file()
    assert (staging / "run_benchmark.py").is_file()
    assert (staging / "verify_cmd.txt").is_file()
