"""Regression tests ensuring awpredict CLI and core modules defer heavy imports."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys

import pytest

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _run_python(
    code: str, env_overrides: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("AW_REPO_STATE", None)
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=30,
    )


def test_core_module_imports_do_not_eagerly_import_torch_or_numpy():
    script = (
        "import json, sys\n"
        "from awpredict.core import concept, lewm, mlp\n"
        "lewm.enabled()\n"
        "concept.enabled()\n"
        "print(json.dumps({\n"
        "  'torch': 'torch' in sys.modules,\n"
        "  'numpy': 'numpy' in sys.modules,\n"
        "  'lewm_torch_ok': bool(lewm._TORCH_OK),\n"
        "  'mlp_torch_ok': bool(mlp._TORCH_AVAILABLE),\n"
        "  'concept_enabled': bool(concept.enabled()),\n"
        "}))\n"
    )
    proc = _run_python(script)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip())
    assert data["torch"] is False
    assert data["numpy"] is False
    assert data["lewm_torch_ok"] is _HAS_TORCH
    assert data["mlp_torch_ok"] is _HAS_TORCH
    assert data["concept_enabled"] is _HAS_TORCH


def test_cli_engines_skips_torch_and_awgit_state_by_default():
    script = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "from awpredict import cli\n"
        "buf = io.StringIO()\n"
        "with redirect_stdout(buf):\n"
        "    rc = cli.main(['--json', 'engines'])\n"
        "print(json.dumps({\n"
        "  'rc': rc,\n"
        "  'torch': 'torch' in sys.modules,\n"
        "  'awgit_state': 'awgit.state' in sys.modules,\n"
        "  'rows': json.loads(buf.getvalue()),\n"
        "}))\n"
    )
    proc = _run_python(script)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip())
    assert data["rc"] == 0
    assert data["torch"] is False
    assert data["awgit_state"] is False
    engines = {r["engine"]: r for r in data["rows"]}
    assert engines["mlp"]["usable"] is True
    assert engines["concept"]["usable"] is _HAS_TORCH


@pytest.mark.skipif(not _HAS_TORCH, reason="torch not installed")
def test_lazy_torch_activation_and_getattr_work_across_all_engines():
    from awpredict.core import concept, lewm, mlp

    assert mlp.torch is not None
    assert mlp.nn is not None
    m_mlp = mlp.MLPWorldModel()
    assert m_mlp.ok is True
    emb = m_mlp.encode("state-0")
    assert emb is not None and len(emb) == 768

    assert lewm._Encoder is not None
    m_lewm = lewm.LeWorldModel(grid=16, device="cpu", seed=0)
    assert m_lewm.ok is True
    z = m_lewm.encode([[0] * 16 for _ in range(16)])
    assert z is not None

    assert concept._ConceptNet is not None
    m_concept = concept.ConceptWorldModel(
        d_in=8, dim=16, k=2, segments=2, codes=4, levels=1, layers=1, heads=2
    )
    assert m_concept.ok is True
    assert m_concept.encode([[0.1] * 8 for _ in range(4)]) is not None
