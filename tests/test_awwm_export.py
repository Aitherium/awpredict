"""Tests for awpredict.export (lazy imports, AWWM packing, manifest, LeWM ONNX + SVD bridge)."""

from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_NUMPY = importlib.util.find_spec("numpy") is not None
_HAS_ONNX = importlib.util.find_spec("onnx") is not None
_HAS_ORT = importlib.util.find_spec("onnxruntime") is not None
_HAS_EXPORT_DEPS = _HAS_TORCH and _HAS_NUMPY and _HAS_ONNX and _HAS_ORT


def _run_py(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )


def test_export_lazy_imports_do_not_load_torch_numpy_or_onnx():
    script = (
        "import json, sys\n"
        "import awpredict\n"
        "import awpredict.export\n"
        "from awpredict.export import awwm, cli, lewm_onnx\n"
        "assert awwm.AWWM_MAGIC == 0x4D575741\n"
        "assert lewm_onnx.ACTION_DIM == 25\n"
        "assert callable(cli.main)\n"
        "print(json.dumps({\n"
        "  'torch': 'torch' in sys.modules,\n"
        "  'numpy': 'numpy' in sys.modules,\n"
        "  'onnx': 'onnx' in sys.modules,\n"
        "  'onnxruntime': 'onnxruntime' in sys.modules,\n"
        "}))\n"
    )
    proc = _run_py(script)
    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(proc.stdout.strip())
    assert loaded == {
        "torch": False,
        "numpy": False,
        "onnx": False,
        "onnxruntime": False,
    }


def test_awwm_header_pack_and_inspect_roundtrip(tmp_path: Path):
    from awpredict.export import (
        AWWM_ARCH_JEPA,
        AWWM_FLAG_RESIDUAL_Z,
        AWWM_HEADER_SIZE,
        AWWM_MAGIC,
        pack_awwm_bundle,
        read_awwm_header,
    )

    plan_path = tmp_path / "model.plan"
    enc_blob = b"ENC" * 45  # 135 bytes -> tests 128-byte padding before transition
    tr_blob = b"TRT" * 100

    res = pack_awwm_bundle(
        plan_path,
        encoder_bytes=enc_blob,
        transition_bytes=tr_blob,
        max_batch=1024,
        latent_dim=256,
        action_dim=25,
        max_horizon=20,
        arch_flags=AWWM_ARCH_JEPA,
        flags=AWWM_FLAG_RESIDUAL_Z,
        gamma=0.99,
        sigma_min=1e-4,
        sigma_max=10.0,
        latent_clip=20.0,
    )
    assert res["ok"] is True
    assert res["encoder_offset"] == AWWM_HEADER_SIZE
    assert res["encoder_size"] == len(enc_blob)
    assert res["transition_offset"] % 128 == 0
    assert res["transition_offset"] >= AWWM_HEADER_SIZE + len(enc_blob)
    assert res["transition_size"] == len(tr_blob)
    assert len(res["sha256"]) == 64

    hdr = read_awwm_header(plan_path)
    assert hdr["magic"] == AWWM_MAGIC
    assert hdr["version"] == 1
    assert hdr["arch"] == "jepa"
    assert hdr["residual_z"] is True
    assert hdr["fp16"] is False
    assert hdr["max_batch"] == 1024
    assert hdr["latent_dim"] == 256
    assert hdr["action_dim"] == 25
    assert hdr["max_horizon"] == 20
    assert hdr["latent_clip"] == pytest.approx(20.0)

    raw = plan_path.read_bytes()
    assert raw[hdr["encoder_offset"] : hdr["encoder_offset"] + hdr["encoder_size"]] == enc_blob
    assert (
        raw[hdr["transition_offset"] : hdr["transition_offset"] + hdr["transition_size"]] == tr_blob
    )

    bad = tmp_path / "bad_magic.plan"
    bad.write_bytes(struct.pack("<I", 0x12345678) + raw[4:])
    with pytest.raises(ValueError, match="magic"):
        read_awwm_header(bad)


def test_manifest_build_write_and_validate(tmp_path: Path):
    from awpredict.export import (
        build_export_manifest,
        validate_export_manifest,
        write_export_manifest,
    )

    m = build_export_manifest(
        latent_dim=8192,
        action_dim=25,
        max_batch=1024,
        max_horizon=20,
        arch="jepa",
        latent_clip=20.0,
        sha256="a" * 64,
    )
    assert validate_export_manifest(m) == []

    m_path = write_export_manifest(tmp_path / "manifest.json", m)
    loaded = json.loads(m_path.read_text(encoding="utf-8"))
    assert validate_export_manifest(loaded) == []

    bad = dict(m)
    bad["max_batch"] = 64
    bad["max_horizon"] = 5
    bad["sha256"] = "short"
    errs = validate_export_manifest(bad)
    assert len(errs) == 3

    bad_fmt = dict(m)
    bad_fmt["format"] = "wrong-format-v99"
    fmt_errs = validate_export_manifest(bad_fmt)
    assert any("wrong-format-v99" in e for e in fmt_errs), fmt_errs


def test_read_awwm_header_rejects_invalid_bounds(tmp_path: Path):
    from awpredict.export import AWWM_HEADER_FMT, AWWM_MAGIC, read_awwm_header

    def _write_hdr(
        name: str,
        *,
        max_batch: int = 1024,
        latent_dim: int = 256,
        action_dim: int = 25,
        max_horizon: int = 20,
        gamma: float = 0.99,
        sigma_min: float = 1e-4,
        sigma_max: float = 10.0,
        latent_clip: float = 0.0,
    ) -> Path:
        p = tmp_path / name
        hdr = struct.pack(
            AWWM_HEADER_FMT,
            AWWM_MAGIC,
            1,
            0,
            0,
            128,
            256,
            max_batch,
            latent_dim,
            action_dim,
            max_horizon,
            1,
            2,
            gamma,
            sigma_min,
            sigma_max,
            latent_clip,
            bytes(48),
        )
        p.write_bytes(hdr + bytes(256))
        return p

    for fname, kw in [
        ("zero_batch.plan", {"max_batch": 0}),
        ("zero_latent.plan", {"latent_dim": 0}),
        ("zero_action.plan", {"action_dim": 0}),
        ("zero_horizon.plan", {"max_horizon": 0}),
        ("bad_gamma_hi.plan", {"gamma": 5.0}),
        ("bad_gamma_zero.plan", {"gamma": 0.0}),
        ("bad_gamma_nan.plan", {"gamma": float("nan")}),
        ("neg_sigma_min.plan", {"sigma_min": -0.1}),
        ("inverted_sigma.plan", {"sigma_min": 10.0, "sigma_max": 1.0}),
        ("neg_lclip.plan", {"latent_clip": -5.0}),
    ]:
        with pytest.raises(ValueError):
            read_awwm_header(_write_hdr(fname, **kw))


def test_projected_latent_clip_default_resolution():
    from awpredict.export import resolve_latent_clip
    from awpredict.export.cli import build_parser

    assert resolve_latent_clip("exact") == pytest.approx(20.0)
    assert resolve_latent_clip("projected") == pytest.approx(0.0)
    assert resolve_latent_clip("projected_mlp") == pytest.approx(0.0)
    assert resolve_latent_clip("projected", 12.5) == pytest.approx(12.5)
    assert resolve_latent_clip("exact", 0.0) == pytest.approx(0.0)

    ns = build_parser().parse_args(
        ["export", "--ckpt", "a.ckpt", "--out-dir", "out", "--latent-mode", "projected_mlp"]
    )
    assert ns.latent_clip is None


def test_cli_inspect_and_validate_manifest(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    from awpredict.export import (
        build_export_manifest,
        pack_awwm_bundle,
        write_export_manifest,
    )
    from awpredict.export.cli import main

    plan_path = tmp_path / "test.plan"
    pack_res = pack_awwm_bundle(plan_path, transition_bytes=b"FAKE_TRT_BYTES")
    manifest_path = write_export_manifest(
        tmp_path / "test.manifest.json",
        build_export_manifest(
            latent_dim=256,
            action_dim=25,
            max_batch=1024,
            max_horizon=20,
            sha256=pack_res["sha256"],
        ),
    )

    assert main(["--inspect", str(plan_path)]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["max_batch"] == 1024
    assert inspected["action_dim"] == 25

    assert main(["validate-manifest", str(manifest_path)]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["ok"] is True


@pytest.mark.skipif(not _HAS_NUMPY, reason="numpy not installed")
def test_pack_lewm_actions_layout_and_coords():
    import numpy as np
    from awpredict.export import ACTION_DIM, pack_lewm_actions

    ctx = np.arange(16, dtype=np.float32) * 0.1
    packed = pack_lewm_actions(
        ["ACTION1", "ACTION6"],
        game_ctx=ctx,
        click_xy=[(-1, -1), (16, 32)],
        grid_size=64,
    )
    assert packed.shape == (2, ACTION_DIM)
    assert packed.dtype == np.float32
    assert packed[0, 0] == pytest.approx(1.0)
    assert packed[1, 5] == pytest.approx(1.0)
    assert np.allclose(packed[0, 7:23], ctx)
    assert np.allclose(packed[0, 23:25], [-1.0, -1.0])
    assert np.allclose(packed[1, 23:25], [16.0 / 64.0, 32.0 / 64.0])


@pytest.mark.skipif(not _HAS_EXPORT_DEPS, reason="torch/numpy/onnx/onnxruntime required")
def test_lewm_exact_and_projected_onnx_export_and_ort_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import numpy as np
    from awpredict.core.lewm import LeWorldModel
    from awpredict.export import (
        ACTION_DIM,
        export_lewm_checkpoint,
        fit_svd_projection,
        pack_lewm_actions,
        verify_onnx_parity,
    )

    monkeypatch.setenv("ARC_WM_SPATIAL", "1")
    monkeypatch.setenv("ARC_WM_DCH", "8")
    monkeypatch.setenv("ARC_WM_CTX_DIM", "16")
    monkeypatch.setenv("ARC_WM_COORD_PLANES", "2")
    monkeypatch.setenv("ARC_WM_VALUE_HEAD", "1")
    monkeypatch.setenv("ARC_WM_INV_DETACHED", "1")

    m = LeWorldModel(grid=16, n_actions=7, device="cpu", seed=42)
    assert m.ok is True
    assert m.spatial is True
    assert m.D == 8 * 4 * 4

    rng = np.random.default_rng(123)
    grids = rng.integers(0, 16, size=(48, 16, 16), dtype=np.uint8)
    for i in range(0, 32, 2):
        m.observe(grids[i], int(i % 7), grids[i + 1], game="ls20-0001")
    m.train_step()

    ckpt_path = tmp_path / "synth_lewm.ckpt"
    assert m.save(str(ckpt_path)) is True

    # Exact mode end-to-end export + ORT parity
    exact_dir = tmp_path / "exact"
    res_exact = export_lewm_checkpoint(
        ckpt_path,
        exact_dir,
        manifest_path=exact_dir / "manifest.json",
        latent_mode="exact",
        verify_ort=True,
    )
    assert res_exact["ok"] is True
    assert res_exact["manifest"]["latent_clip"] == pytest.approx(20.0)
    assert res_exact["manifest"]["latent_dim"] == m.D
    assert res_exact["manifest"]["action_dim"] == ACTION_DIM
    assert res_exact["ort_parity"]["encoder"]["max_abs_diff"] < 1e-4
    assert res_exact["ort_parity"]["transition"]["max_abs_diff"] < 1e-4

    # Verify action differentiation & click sensitivity against PyTorch predictor on patterned grid
    pat = np.array([[(r * 3 + c * 5) % 16 for c in range(16)] for r in range(16)], dtype=np.int64)
    z = m.encode(pat)
    gctx = m._game_ctx(["ls20-0001"]).squeeze(0).detach().numpy()
    a0 = pack_lewm_actions(0, batch_size=1, game_ctx=gctx, grid_size=16)
    a5_click = pack_lewm_actions(5, batch_size=1, game_ctx=gctx, click_xy=[(8, 12)], grid_size=16)

    import onnxruntime as ort

    sess = ort.InferenceSession(
        res_exact["onnx"]["transition_onnx"], providers=["CPUExecutionProvider"]
    )
    z_np = z.detach().numpy()[None, :]
    out0 = sess.run(None, {"za": np.concatenate([z_np, a0], axis=-1)})[0]
    out5 = sess.run(None, {"za": np.concatenate([z_np, a5_click], axis=-1)})[0]
    assert out0.shape == (1, m.D + 3)
    assert np.all(np.isfinite(out0))
    assert np.linalg.norm(out0[0, : m.D] - out5[0, : m.D]) > 1e-5

    # Check exact match with LeWorldModel.predict for delta_z
    pt_z_next = m.predict(z, ("ACTION6", 8, 12), game="ls20-0001").detach().numpy()
    assert np.allclose(z_np[0] + out5[0, : m.D], pt_z_next, atol=1e-4)

    # Projected mode SVD bridge + export
    proj_dir = tmp_path / "projected"
    svd = fit_svd_projection(m, grids, proj_dim=24, save_path=tmp_path / "bridge.npz")
    p_mat = svd["proj_matrix"]
    assert p_mat.shape == (m.D, 24)
    assert np.allclose(p_mat.T @ p_mat, np.eye(24), atol=1e-4)
    assert (tmp_path / "bridge.npz").is_file()

    res_proj = export_lewm_checkpoint(
        ckpt_path,
        proj_dir,
        manifest_path=proj_dir / "manifest.json",
        latent_mode="projected",
        proj_dim=24,
        verify_ort=True,
    )
    assert res_proj["ok"] is True
    assert res_proj["manifest"]["latent_clip"] == pytest.approx(0.0)
    assert res_proj["manifest"]["latent_dim"] == 24
    assert res_proj["manifest"]["latent_projection_bridge"]["mode"] == "projected_svd"
    assert res_proj["ort_parity"]["encoder"]["max_abs_diff"] < 1e-4
    assert res_proj["ort_parity"]["transition"]["max_abs_diff"] < 1e-4
    # Re-verify verify_onnx_parity helper directly on a batch of 4
    from awpredict.export import LeWMTransitionExportWrapper

    bridge = np.load(proj_dir / "projection_bridge.npz")
    tr_wrap = LeWMTransitionExportWrapper(
        m,
        latent_mode="projected",
        proj_matrix=bridge["proj_matrix"],
        proj_mean=bridge["proj_mean"],
    )
    za_batch = np.concatenate(
        [
            np.repeat((z_np - bridge["proj_mean"]) @ bridge["proj_matrix"], 4, axis=0),
            pack_lewm_actions(
                [0, 1, 2, 5], click_xy=[(-1, -1), (-1, -1), (-1, -1), (4, 8)], grid_size=16
            ),
        ],
        axis=-1,
    ).astype(np.float32)
    p_check = verify_onnx_parity(tr_wrap, res_proj["onnx"]["transition_onnx"], [("za", za_batch)])
    assert p_check["ok"] is True


@pytest.mark.skipif(not _HAS_EXPORT_DEPS, reason="torch/numpy/onnx/onnxruntime required")
def test_lewm_projected_mlp_distillation_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import numpy as np
    from awpredict.core.lewm import LeWorldModel
    from awpredict.export import (
        distill_projected_dynamics,
        export_lewm_checkpoint,
        fit_svd_projection,
        pack_lewm_actions,
    )

    monkeypatch.setenv("ARC_WM_SPATIAL", "1")
    monkeypatch.setenv("ARC_WM_DCH", "8")
    monkeypatch.setenv("ARC_WM_CTX_DIM", "16")
    monkeypatch.setenv("ARC_WM_COORD_PLANES", "2")
    monkeypatch.setenv("ARC_WM_VALUE_HEAD", "1")
    monkeypatch.setenv("ARC_WM_INV_DETACHED", "1")

    m = LeWorldModel(grid=16, n_actions=7, device="cpu", seed=99)
    rng = np.random.default_rng(7)
    grids = rng.integers(0, 16, size=(24, 16, 16), dtype=np.uint8)
    for i in range(0, 20, 2):
        m.observe(grids[i], int(i % 7), grids[i + 1], game="ls20-0001")
    m.train_step()

    ckpt_path = tmp_path / "synth_distill.ckpt"
    assert m.save(str(ckpt_path)) is True

    import torch

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    svd = fit_svd_projection(m, grids, proj_dim=16)
    dist = distill_projected_dynamics(
        m,
        ckpt,
        svd["proj_matrix"],
        svd["proj_mean"],
        hidden_dim=64,
        epochs=6,
        batch_size=8,
        save_path=tmp_path / "dyn.npz",
    )
    assert (tmp_path / "dyn.npz").is_file()
    assert dist["metrics"]["train_pairs"] > 0
    assert "val_dz_cosine_sim" in dist["metrics"]

    out_dir = tmp_path / "distilled_export"
    res = export_lewm_checkpoint(
        ckpt_path,
        out_dir,
        manifest_path=out_dir / "manifest.json",
        latent_mode="projected_mlp",
        proj_dim=16,
        verify_ort=True,
    )
    assert res["ok"] is True
    assert res["manifest"]["latent_clip"] == pytest.approx(0.0)
    assert res["manifest"]["latent_projection_bridge"]["mode"] == "projected_svd_mlp"
    assert "distillation" in res["manifest"]["latent_projection_bridge"]
    assert "val_student_click_diff_mean" in dist["metrics"]
    assert "val_collapsed_student_dz_norm_mean" in dist["metrics"]
    scope = res["manifest"].get("teacher_conditioning_scope", {})
    assert scope.get("total_buffer_transitions") == int(ckpt["buf_ids_t"].shape[0])
    assert scope.get("plane1_http_rollout_schema", {}).get("initial_latent_key") == "z_init"
    assert res["ort_parity"]["transition"]["max_abs_diff"] < 1e-4

    # Verify action packing + ORT forward on distilled student
    z = m.encode(grids[0].astype(np.int64)).detach().numpy()
    bridge = np.load(out_dir / "projection_bridge.npz")
    z_proj = ((z - bridge["proj_mean"]) @ bridge["proj_matrix"])[None, :].astype(np.float32)
    acts = pack_lewm_actions([0, 3], batch_size=2, grid_size=16)
    za = np.concatenate([np.repeat(z_proj, 2, axis=0), acts], axis=-1)
    import onnxruntime as ort

    sess = ort.InferenceSession(res["onnx"]["transition_onnx"], providers=["CPUExecutionProvider"])
    out = sess.run(None, {"za": za})[0]
    assert out.shape == (2, 19)
    assert np.all(np.isfinite(out))
