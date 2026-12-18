"""ONNX export, SVD projection bridge, TensorRT build, and ORT parity for LeWorldModel."""

from __future__ import annotations

import json
import os
import subprocess
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .awwm import (
    AWWM_ARCH_JEPA,
    AWWM_FLAG_RESIDUAL_Z,
    build_export_manifest,
    pack_awwm_bundle,
    read_awwm_header,
    sha256_file,
    write_export_manifest,
)

ACTION_DIM = 25
ACTION_LAYOUT: dict[str, Any] = {
    "onehot": [0, 7],
    "game_ctx": [7, 23],
    "click_xy_norm": [23, 25],
    "coord_free_sentinel": [-1.0, -1.0],
}

_DEFAULT_TRTEXEC = "/opt/awzeal/bin/trtexec"
_DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"
_DEFAULT_WSL_LIB_DIR = "/usr/lib/wsl/lib"


def _need_numpy() -> Any:
    import numpy as np

    return np


def _need_torch() -> tuple[Any, Any, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as nn_f

    return torch, nn, nn_f


def _need_onnx() -> Any:
    import onnx

    return onnx


def _need_ort() -> Any:
    import onnxruntime as ort

    return ort


@contextmanager
def _aligned_lewm_env(cfg: dict[str, Any]) -> Iterator[None]:
    """Temporarily align env vars that LeWorldModel.load reads from os.environ."""
    mapping = {
        "ARC_WM_SPATIAL": "1" if cfg.get("spatial", True) else "0",
        "ARC_WM_CTX_DIM": str(int(cfg.get("ctx_dim", 16))),
        "ARC_WM_COORD_PLANES": str(int(cfg.get("coord_planes", 2))),
        "ARC_WM_INV_HIDDEN": str(int(cfg.get("inv_hidden", 64))),
        "ARC_WM_GAME_SLOTS": str(int(cfg.get("n_game_slots", 64))),
        "ARC_WM_GAME_KEY": str(cfg.get("game_key", "prefix")),
    }
    prev = {k: os.environ.get(k) for k in mapping}
    try:
        for k, v in mapping.items():
            os.environ[k] = v
        yield
    finally:
        for k, old in prev.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def load_lewm_for_export(
    ckpt_path: str | Path,
    *,
    device: str = "cpu",
) -> tuple[Any, dict[str, Any]]:
    """Load a ``LeWorldModel`` checkpoint into eval mode for ONNX export."""
    torch, _, _ = _need_torch()
    from awpredict.core.lewm import LeWorldModel

    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"LeWM checkpoint not found: {p}")

    ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    with _aligned_lewm_env(cfg):
        model = LeWorldModel.load(str(p), device=device)

    if not getattr(model, "ok", False):
        raise RuntimeError(f"Failed to load LeWorldModel from {p}")
    if not getattr(model, "spatial", False):
        raise RuntimeError(f"Checkpoint {p} is non-spatial; spatial=True is required")

    for attr in ("encoder", "predictor", "decoder", "idm", "value_head", "fs_adapter", "game_emb"):
        mod = getattr(model, attr, None)
        if mod is not None:
            mod.eval()
    return model, ckpt


def pack_lewm_actions(
    actions: Any,
    *,
    batch_size: int | None = None,
    horizon: int | None = None,
    game_ctx: Any = None,
    click_xy: Any = None,
    grid_size: int = 64,
    n_discrete: int = 7,
) -> Any:
    """Pack discrete actions, game context, and click coords into ``float32[..., 25]``."""
    np = _need_numpy()

    def _to_idx(val: Any) -> int:
        if isinstance(val, str):
            s = val.strip().upper()
            if s.startswith("ACTION"):
                s = s[6:].split("(", 1)[0].strip()
            idx = int(s) - 1
        else:
            idx = int(val)
        if idx < 0 or idx >= n_discrete:
            raise ValueError(f"action index {idx} out of [0, {n_discrete})")
        return idx

    if isinstance(actions, (int, str)):
        b = int(batch_size or 1)
        if horizon is None:
            idx_arr = np.full((b,), _to_idx(actions), dtype=np.int64)
        else:
            idx_arr = np.full((b, int(horizon)), _to_idx(actions), dtype=np.int64)
    else:
        arr = np.asarray(actions)
        if arr.dtype.kind in ("U", "S", "O"):
            flat_mapped = [_to_idx(v) for v in arr.reshape(-1).tolist()]
            arr = np.asarray(flat_mapped, dtype=np.int64).reshape(arr.shape)
        if arr.ndim == 0:
            b = int(batch_size or 1)
            idx_arr = np.full((b,), int(arr.item()), dtype=np.int64)
        elif arr.ndim == 1:
            if horizon is not None:
                idx_arr = np.broadcast_to(arr[:, None], (arr.shape[0], int(horizon))).astype(
                    np.int64
                )
            else:
                idx_arr = arr.astype(np.int64)
        elif arr.ndim == 2:
            idx_arr = arr.astype(np.int64)
        else:
            raise ValueError(f"Expected 0D/1D/2D actions, got shape {tuple(arr.shape)}")

    if batch_size is not None and idx_arr.shape[0] == 1 and int(batch_size) > 1:
        idx_arr = np.broadcast_to(idx_arr, (int(batch_size), *idx_arr.shape[1:])).copy()

    prefix = idx_arr.shape
    out = np.zeros((*prefix, ACTION_DIM), dtype=np.float32)

    flat_idx = idx_arr.reshape(-1)
    if np.any((flat_idx < 0) | (flat_idx >= n_discrete)):
        raise ValueError(f"Action indices must be in [0, {n_discrete})")
    onehot = np.zeros((flat_idx.shape[0], n_discrete), dtype=np.float32)
    onehot[np.arange(flat_idx.shape[0]), flat_idx] = 1.0
    out[..., :7] = onehot.reshape(*prefix, n_discrete)

    if game_ctx is not None:
        g_arr = np.asarray(game_ctx, dtype=np.float32)
        if g_arr.ndim == 1:
            if g_arr.shape[0] != 16:
                raise ValueError(f"Expected game_ctx dim 16, got {g_arr.shape[0]}")
            out[..., 7:23] = g_arr
        elif g_arr.ndim == 2:
            if len(prefix) == 1:
                out[:, 7:23] = g_arr
            else:
                out[:, :, 7:23] = g_arr[:, None, :]
        elif g_arr.ndim == 3:
            out[..., 7:23] = g_arr
        else:
            raise ValueError(f"Unsupported game_ctx shape {tuple(g_arr.shape)}")

    out[..., 23:25] = -1.0
    if click_xy is not None:
        c_arr = np.asarray(click_xy, dtype=np.float32)
        if c_arr.shape[-1] != 2:
            raise ValueError(f"click_xy last dim must be 2, got {tuple(c_arr.shape)}")
        has = (c_arr[..., 0] >= 0.0) & (c_arr[..., 1] >= 0.0)
        norm = np.where(has[..., None], c_arr / float(grid_size), -1.0).astype(np.float32)
        if norm.ndim == 1:
            out[..., 23:25] = norm
        elif norm.ndim == 2:
            if len(prefix) == 1:
                out[:, 23:25] = norm
            else:
                out[:, :, 23:25] = norm[:, None, :]
        elif norm.ndim == 3:
            out[..., 23:25] = norm
        else:
            raise ValueError(f"Unsupported click_xy shape {tuple(c_arr.shape)}")

    return np.ascontiguousarray(out, dtype=np.float32)


def fit_svd_projection(
    model: Any,
    grids: Any,
    *,
    proj_dim: int = 256,
    max_samples: int = 2048,
    batch_size: int = 128,
    val_frac: float = 0.2,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fit an orthonormal SVD projection bridge ``P: R^D_raw -> R^proj_dim`` on encoded grids."""
    np = _need_numpy()
    torch, _, _ = _need_torch()

    if isinstance(grids, torch.Tensor):
        grid_t = grids.detach().cpu().long()
    else:
        grid_t = torch.as_tensor(np.asarray(grids), dtype=torch.long)

    if grid_t.ndim != 3:
        raise ValueError(f"Expected grids shape [N, G, G], got {tuple(grid_t.shape)}")

    n_total = int(grid_t.shape[0])
    if n_total < 2:
        raise ValueError("Need at least 2 grids to fit SVD projection")
    if n_total > max_samples:
        step = max(1, n_total // max_samples)
        grid_t = grid_t[::step][:max_samples]
        n_total = int(grid_t.shape[0])

    latents: list[Any] = []
    dev = getattr(model, "device", "cpu")
    with torch.no_grad():
        for i in range(0, n_total, max(1, int(batch_size))):
            chunk = grid_t[i : i + int(batch_size)].to(dev)
            z = model.encoder(chunk)
            latents.append(z.detach().cpu().numpy().astype(np.float32))

    z_all = np.concatenate(latents, axis=0)
    d_raw = int(z_all.shape[1])
    if proj_dim <= 0 or proj_dim > d_raw:
        raise ValueError(f"proj_dim={proj_dim} out of range (0, {d_raw}]")

    n_val = max(1, int(round(n_total * float(val_frac)))) if n_total >= 5 else 0
    n_train = n_total - n_val
    if n_train < proj_dim and n_total >= proj_dim:
        n_train = n_total
        n_val = 0

    z_train = z_all[:n_train]
    z_val = z_all[n_train:] if n_val > 0 else z_train

    z_mean = z_train.mean(axis=0).astype(np.float32)
    z_centered = (z_train - z_mean).astype(np.float32)
    if z_centered.shape[0] < d_raw and z_centered.shape[0] <= 2500:
        gram = (z_centered @ z_centered.T).astype(np.float64)
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        singular_values = np.sqrt(evals)
        u_mat = evecs[:, order]
        keep = singular_values > 1e-8
        vt = (u_mat[:, keep].T @ z_centered.astype(np.float64)) / singular_values[keep, None]
    else:
        _, singular_values, vt = np.linalg.svd(z_centered, full_matrices=False)

    if vt.shape[0] >= proj_dim:
        proj_matrix = vt[:proj_dim].T.astype(np.float32)
    else:
        rng = np.random.default_rng(0)
        q_init = np.concatenate(
            [vt.T, rng.standard_normal((d_raw, proj_dim - vt.shape[0]))], axis=1
        )
        q, _ = np.linalg.qr(q_init)
        proj_matrix = q[:, :proj_dim].astype(np.float32)

    total_energy = float(np.sum(singular_values**2)) + 1e-12
    kept_energy = float(np.sum(singular_values[: min(proj_dim, singular_values.shape[0])] ** 2))
    explained_var = kept_energy / total_energy

    z_val_proj = (z_val - z_mean) @ proj_matrix
    z_val_rec = z_mean + (z_val_proj @ proj_matrix.T)
    diff = z_val - z_val_rec
    val_mse = float(np.mean(diff**2))
    val_rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(z_val) + 1e-12))

    norms_ref = np.linalg.norm(z_val, axis=1) + 1e-12
    norms_rec = np.linalg.norm(z_val_rec, axis=1) + 1e-12
    cos_sims = np.sum(z_val * z_val_rec, axis=1) / (norms_ref * norms_rec)
    val_cos = float(np.mean(cos_sims))

    metrics = {
        "raw_dim": d_raw,
        "proj_dim": int(proj_dim),
        "train_samples": int(n_train),
        "val_samples": int(z_val.shape[0]),
        "explained_variance_ratio": round(explained_var, 6),
        "val_mse": round(val_mse, 8),
        "val_rel_l2": round(val_rel_l2, 6),
        "val_cosine_sim": round(val_cos, 6),
    }

    if save_path is not None:
        sp = Path(save_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            sp,
            proj_matrix=proj_matrix,
            proj_mean=z_mean,
            singular_values=singular_values.astype(np.float32),
        )

    return {
        "proj_matrix": proj_matrix,
        "proj_mean": z_mean,
        "singular_values": singular_values.astype(np.float32),
        "metrics": metrics,
    }


def _build_wrappers() -> tuple[type[Any], type[Any]]:
    torch, nn, nn_f = _need_torch()

    class _LeWMEncoderExportWrapper(nn.Module):
        def __init__(
            self,
            model: Any,
            *,
            latent_mode: str = "exact",
            proj_matrix: Any = None,
            proj_mean: Any = None,
        ) -> None:
            super().__init__()
            if latent_mode not in ("exact", "projected"):
                raise ValueError(f"Unsupported latent_mode: {latent_mode!r}")
            self.encoder = model.encoder
            self.n_colors = int(model.C)
            self.latent_mode = latent_mode
            if latent_mode == "projected":
                if proj_matrix is None or proj_mean is None:
                    raise ValueError("proj_matrix and proj_mean are required for projected mode")
                self.register_buffer(
                    "proj_matrix", torch.as_tensor(proj_matrix, dtype=torch.float32)
                )
                self.register_buffer("proj_mean", torch.as_tensor(proj_mean, dtype=torch.float32))
            else:
                self.proj_matrix = None
                self.proj_mean = None

        def forward(self, grid: Any) -> Any:
            ids = torch.clamp(grid.long(), 0, self.n_colors - 1)
            z_raw = self.encoder(ids)
            if self.latent_mode == "projected":
                return (z_raw - self.proj_mean.unsqueeze(0)) @ self.proj_matrix
            return z_raw

    class _LeWMTransitionExportWrapper(nn.Module):
        def __init__(
            self,
            model: Any,
            *,
            latent_mode: str = "exact",
            proj_matrix: Any = None,
            proj_mean: Any = None,
            novelty_w: float = 1.0,
            change_w: float = 1.0,
            value_w: float = 0.1,
            done_logit: float = -10.0,
        ) -> None:
            super().__init__()
            if latent_mode not in ("exact", "projected"):
                raise ValueError(f"Unsupported latent_mode: {latent_mode!r}")

            self.latent_mode = latent_mode
            self.raw_dim = int(model.D)
            self.dch = int(model.Dch)
            self.gh = int(model.Gh)
            self.gw = int(model.Gw)
            self.grid_size = int(model.G)
            self.n_actions = int(model.A)
            self.ctx_dim = int(getattr(model, "ctx_dim", 0))
            self.coord_planes = int(getattr(model, "coord_planes", 0))
            self.coord_sigma = float(getattr(model, "coord_sigma", 1.0))

            self.novelty_w = float(novelty_w)
            self.change_w = float(change_w)
            self.value_w = float(value_w)
            self.done_logit = float(done_logit)

            self.predictor = model.predictor
            self.value_head = getattr(model, "value_head", None)
            self.idm = getattr(model, "idm", None)
            self.fs_adapter = getattr(model, "fs_adapter", None)

            if latent_mode == "projected":
                if proj_matrix is None or proj_mean is None:
                    raise ValueError("proj_matrix and proj_mean are required for projected mode")
                pm = torch.as_tensor(proj_matrix, dtype=torch.float32)
                pmean = torch.as_tensor(proj_mean, dtype=torch.float32)
                if pm.shape[0] != self.raw_dim:
                    raise ValueError(f"proj_matrix rows {pm.shape[0]} != raw_dim {self.raw_dim}")
                self.latent_dim = int(pm.shape[1])
                self.register_buffer("proj_matrix", pm)
                self.register_buffer("proj_mean", pmean)
            else:
                self.latent_dim = self.raw_dim
                self.proj_matrix = None
                self.proj_mean = None

            z_ema = getattr(model, "_z_ema", None)
            if z_ema is not None:
                self.register_buffer("z_ema", z_ema.detach().clone().float())
            else:
                self.z_ema = None

            gy = torch.arange(self.gh, dtype=torch.float32).view(1, -1, 1)
            gx = torch.arange(self.gw, dtype=torch.float32).view(1, 1, -1)
            self.register_buffer("gy", gy)
            self.register_buffer("gx", gx)
            self.register_buffer("ones_hw", torch.ones(1, self.gh, self.gw, dtype=torch.float32))

        def _build_coord(self, click_xy_norm: Any) -> Any:
            has_x = (click_xy_norm[:, 0] >= 0.0).to(click_xy_norm.dtype)
            has_y = (click_xy_norm[:, 1] >= 0.0).to(click_xy_norm.dtype)
            has = (has_x * has_y).view(-1, 1, 1)

            s = float(self.grid_size) / float(self.gh)
            ax = torch.clamp(click_xy_norm[:, 0], min=0.0) * float(self.grid_size)
            ay = torch.clamp(click_xy_norm[:, 1], min=0.0) * float(self.grid_size)
            cx = (ax + 0.5) / s - 0.5
            cy = (ay + 0.5) / s - 0.5

            d2 = (self.gy - cy.view(-1, 1, 1)) ** 2 + (self.gx - cx.view(-1, 1, 1)) ** 2
            bump = torch.exp(-d2 / (2.0 * (self.coord_sigma**2)))
            plane0 = bump * has
            if self.coord_planes == 1:
                return plane0.unsqueeze(1)
            plane1 = has * self.ones_hw
            if self.coord_planes == 2:
                return torch.stack([plane0, plane1], dim=1)
            extra = torch.zeros(
                click_xy_norm.shape[0],
                self.coord_planes - 2,
                self.gh,
                self.gw,
                dtype=click_xy_norm.dtype,
                device=click_xy_norm.device,
            )
            return torch.cat([plane0.unsqueeze(1), plane1.unsqueeze(1), extra], dim=1)

        def forward(self, za: Any) -> Any:
            z_in = za[:, : self.latent_dim]
            act_all = za[:, self.latent_dim :]
            a_onehot = act_all[:, : self.n_actions]
            game_ctx = act_all[:, 7:23]
            click_xy = act_all[:, 23:25]

            if self.latent_mode == "projected":
                z_raw = self.proj_mean.unsqueeze(0) + (z_in @ self.proj_matrix.t())
            else:
                z_raw = z_in

            if self.fs_adapter is not None:
                z_pred_in = self.fs_adapter(z_raw.view(-1, self.dch, self.gh, self.gw)).reshape(
                    -1, self.raw_dim
                )
            else:
                z_pred_in = z_raw

            ctx = game_ctx if self.ctx_dim > 0 else None
            coord = self._build_coord(click_xy) if self.coord_planes > 0 else None
            z_next_raw = self.predictor(z_pred_in, a_onehot, ctx=ctx, coord=coord)
            delta_raw = z_next_raw - z_raw

            if self.latent_mode == "projected":
                delta_z = delta_raw @ self.proj_matrix
            else:
                delta_z = delta_raw

            change = torch.sqrt(torch.clamp((delta_raw * delta_raw).sum(dim=-1), min=1e-12))
            if self.z_ema is not None:
                diff_ema = z_next_raw - self.z_ema.unsqueeze(0)
                novelty = torch.sqrt(torch.clamp((diff_ema * diff_ema).sum(dim=-1), min=1e-12))
            else:
                novelty = torch.zeros_like(change)

            if self.value_head is not None:
                val = self.value_head(z_next_raw)
            else:
                val = torch.zeros_like(change)

            reward = (
                self.novelty_w * novelty + self.change_w * change + self.value_w * val
            ).unsqueeze(-1)

            if self.idm is not None:
                act_logits, _ = self.idm(delta_raw)
                probs = nn_f.softmax(act_logits, dim=-1)
                p_act = (a_onehot * probs).sum(dim=-1)
                u = torch.clamp(1.0 - p_act, min=1e-3, max=10.0)
                raw_sigma = torch.log(torch.exp(u) - 1.0).unsqueeze(-1)
            else:
                raw_sigma = torch.full_like(reward, -3.0)

            raw_done = torch.full_like(reward, self.done_logit)
            return torch.cat([delta_z, reward, raw_sigma, raw_done], dim=-1)

    class _LeWMProjectedMLPWrapper(nn.Module):
        def __init__(
            self,
            latent_dim: int,
            *,
            action_dim: int = ACTION_DIM,
            hidden_dim: int = 384,
            done_logit: float = -10.0,
        ) -> None:
            super().__init__()
            self.latent_dim = int(latent_dim)
            self.action_dim = int(action_dim)
            self.hidden_dim = int(hidden_dim)
            self.done_logit = float(done_logit)

            self.register_buffer("z_proj_mean", torch.zeros(self.latent_dim, dtype=torch.float32))
            self.register_buffer("z_proj_std", torch.ones(self.latent_dim, dtype=torch.float32))

            self.z_in_proj = nn.Linear(self.latent_dim, self.hidden_dim)
            self.act_film = nn.Linear(self.action_dim, 2 * self.hidden_dim)
            self.res_fc1 = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.res_fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.post_fc = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.dz_head = nn.Linear(self.hidden_dim, self.latent_dim)
            self.r_head = nn.Linear(self.hidden_dim, 1)
            self.s_head = nn.Linear(self.hidden_dim, 1)

        def forward(self, za: Any) -> Any:
            z_in = za[:, : self.latent_dim]
            act_all = za[:, self.latent_dim :]
            z_norm = (z_in - self.z_proj_mean.unsqueeze(0)) / self.z_proj_std.unsqueeze(0)
            h_z = nn_f.relu(self.z_in_proj(z_norm))
            mod = self.act_film(act_all)
            gamma, beta = mod.chunk(2, dim=-1)
            h = h_z * (1.0 + gamma) + beta
            h = h + self.res_fc2(nn_f.relu(self.res_fc1(h)))
            h = nn_f.relu(self.post_fc(h))
            delta_z = self.dz_head(h)
            reward = self.r_head(h)
            raw_sigma = self.s_head(h)
            raw_done = torch.full_like(reward, self.done_logit)
            return torch.cat([delta_z, reward, raw_sigma, raw_done], dim=-1)

    return _LeWMEncoderExportWrapper, _LeWMTransitionExportWrapper, _LeWMProjectedMLPWrapper


class LeWMProjectedMLPWrapper:
    """Factory returning an ONNX-exportable fast residual-MLP transition in projected space."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        _, _, mlp_cls = _build_wrappers()
        return mlp_cls(*args, **kwargs)


def resolve_latent_clip(latent_mode: str, latent_clip: float | None = None) -> float:
    """Resolve effective AWWM ``latent_clip`` (0.0 for projected modes unless overridden)."""
    if latent_clip is not None:
        return float(latent_clip)
    return 0.0 if latent_mode in ("projected", "projected_mlp") else 20.0


def distill_projected_dynamics(
    model: Any,
    ckpt: dict[str, Any],
    proj_matrix: Any,
    proj_mean: Any,
    *,
    hidden_dim: int = 384,
    max_states: int = 8192,
    epochs: int = 80,
    batch_size: int = 512,
    lr: float = 2e-3,
    seed: int = 42,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Distill a fast D_proj FiLM residual MLP transition from LeWM teacher transitions."""
    from collections import defaultdict

    np = _need_numpy()
    torch, _, nn_f = _need_torch()

    buf_grids = ckpt.get("buf_ids_t")
    if buf_grids is None or int(buf_grids.shape[0]) < 4:
        raise ValueError("Checkpoint must contain buf_ids_t with >= 4 transitions")

    n_buf = int(buf_grids.shape[0])
    buf_a = ckpt.get("buf_a")
    buf_games = ckpt.get("buf_games") or [None] * n_buf
    buf_ax = ckpt.get("buf_ax")
    buf_ay = ckpt.get("buf_ay")
    buf_chg = ckpt.get("buf_chg")

    rng = np.random.default_rng(int(seed))
    chg_flags = (
        buf_chg.cpu().numpy().astype(bool) if buf_chg is not None else np.ones(n_buf, dtype=bool)
    )
    by_game_chg: dict[str, list[int]] = defaultdict(list)
    by_game_nochg: dict[str, list[int]] = defaultdict(list)
    for idx_i in range(n_buf):
        gkey = str(buf_games[idx_i]) if buf_games[idx_i] is not None else "__none__"
        if chg_flags[idx_i]:
            by_game_chg[gkey].append(idx_i)
        else:
            by_game_nochg[gkey].append(idx_i)

    games_sorted = sorted(set(by_game_chg) | set(by_game_nochg))
    sel_set: set[int] = set()
    per_game = max(120, (int(max_states) // 2) // max(1, len(games_sorted)))
    for gkey in games_sorted:
        ci = by_game_chg.get(gkey, [])
        ni = by_game_nochg.get(gkey, [])
        if ci:
            take_c = min(len(ci), per_game)
            sel_set.update(rng.choice(ci, size=take_c, replace=False).tolist())
        if ni:
            take_n = min(len(ni), max(20, per_game // 4))
            sel_set.update(rng.choice(ni, size=take_n, replace=False).tolist())

    rem_budget = max(0, int(max_states) - len(sel_set))
    if rem_budget > 0:
        chg_pool = [i for i in range(n_buf) if i not in sel_set and chg_flags[i]]
        if chg_pool:
            take_r = min(len(chg_pool), rem_budget)
            sel_set.update(rng.choice(chg_pool, size=take_r, replace=False).tolist())
            rem_budget = max(0, int(max_states) - len(sel_set))
    if rem_budget > 0:
        rest_pool = [i for i in range(n_buf) if i not in sel_set]
        if rest_pool:
            sel_set.update(
                rng.choice(rest_pool, size=min(len(rest_pool), rem_budget), replace=False).tolist()
            )

    sel_idx = np.array(sorted(sel_set), dtype=np.int64)

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(dev_str)
    torch.manual_seed(int(seed))

    teacher = LeWMTransitionExportWrapper(model, latent_mode="exact").to(dev).eval()
    model.encoder.to(dev).eval()
    if getattr(model, "game_emb", None) is not None:
        model.game_emb.to(dev).eval()

    p_t = torch.as_tensor(proj_matrix, dtype=torch.float32, device=dev)
    z_mean_t = torch.as_tensor(proj_mean, dtype=torch.float32, device=dev)
    proj_dim = int(p_t.shape[1])

    sel_grids = buf_grids[sel_idx].long()
    z_raw_list = []
    with torch.no_grad():
        for i in range(0, len(sel_grids), 256):
            z_raw_list.append(model.encoder(sel_grids[i : i + 256].to(dev)))
    z_raw = torch.cat(z_raw_list, dim=0)  # [N, D_raw]
    z_proj = (z_raw - z_mean_t.unsqueeze(0)) @ p_t  # [N, D_proj]

    # Build 4 counterfactual queries per state:
    # 0: logged (a, x, y), 1: alt discrete action, 2 & 3: paired ACTION6(x1,y1) vs ACTION6(x2,y2)
    n_states = int(z_raw.shape[0])
    perm = rng.permutation(n_states)
    n_val = max(1, int(round(0.15 * n_states)))
    val_states = perm[:n_val]
    train_states = perm[n_val:]

    click_act_idx = min(5, max(0, int(model.A) - 1))
    grid_sz = int(model.G)

    def _build_pairs(state_idxs: Any) -> tuple[Any, Any, Any, Any]:
        ns = len(state_idxs)
        s_idx = torch.as_tensor(state_idxs, dtype=torch.long, device=dev)
        z_r = z_raw[s_idx]
        z_p = z_proj[s_idx]

        logged_a = np.array(
            [int(buf_a[int(sel_idx[j])]) if buf_a is not None else 0 for j in state_idxs],
            dtype=np.int64,
        )
        alt1_a = (logged_a + rng.integers(1, max(2, int(model.A)), size=ns)) % int(model.A)
        alt2_a = np.full(ns, click_act_idx, dtype=np.int64)
        alt3_a = np.full(ns, click_act_idx, dtype=np.int64)

        games = [buf_games[int(sel_idx[j])] for j in state_idxs]
        with torch.no_grad():
            if getattr(model, "game_emb", None) is not None:
                slots = torch.tensor(
                    [model._game_slot(g) for g in games], dtype=torch.long, device=dev
                )
                gctx = model.game_emb(slots).detach().cpu().numpy()
            else:
                gctx = np.zeros((ns, 16), dtype=np.float32)

        if buf_ax is not None and buf_ay is not None:
            c_logged = np.stack(
                [[int(buf_ax[int(sel_idx[j])]), int(buf_ay[int(sel_idx[j])])] for j in state_idxs],
                axis=0,
            ).astype(np.float32)
        else:
            c_logged = np.full((ns, 2), -1.0, dtype=np.float32)
        c_alt1 = np.where(
            (alt1_a == click_act_idx)[:, None],
            rng.integers(0, grid_sz, size=(ns, 2)).astype(np.float32),
            -1.0,
        )
        c_alt2 = rng.integers(0, grid_sz, size=(ns, 2)).astype(np.float32)
        c_alt3 = (
            (c_alt2.astype(np.int64) + rng.integers(1, max(2, grid_sz), size=(ns, 2))) % grid_sz
        ).astype(np.float32)

        acts_list, dz_list, rs_list = [], [], []
        for ai, ci in ((logged_a, c_logged), (alt1_a, c_alt1), (alt2_a, c_alt2), (alt3_a, c_alt3)):
            act_t = torch.from_numpy(
                pack_lewm_actions(ai, game_ctx=gctx, click_xy=ci, grid_size=grid_sz)
            ).to(dev)
            outs = []
            with torch.no_grad():
                for k in range(0, ns, 256):
                    za_t = torch.cat([z_r[k : k + 256], act_t[k : k + 256]], dim=-1)
                    outs.append(teacher(za_t))
            full = torch.cat(outs, dim=0)
            acts_list.append(act_t)
            dz_list.append(full[:, : int(model.D)] @ p_t)
            rs_list.append(full[:, int(model.D) : int(model.D) + 2])
        return (
            z_p,
            torch.stack(acts_list, dim=1),
            torch.stack(dz_list, dim=1),
            torch.stack(rs_list, dim=1),
        )

    tr_zp, tr_a, tr_dz, tr_rs = _build_pairs(train_states)
    va_zp, va_a, va_dz, va_rs = _build_pairs(val_states)

    student = LeWMProjectedMLPWrapper(proj_dim, action_dim=ACTION_DIM, hidden_dim=hidden_dim).to(
        dev
    )
    with torch.no_grad():
        student.z_proj_mean.copy_(tr_zp.mean(dim=0))
        student.z_proj_std.copy_(torch.clamp(tr_zp.std(dim=0), min=1e-3))

    opt = torch.optim.AdamW(student.parameters(), lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)))

    n_tr = int(tr_zp.shape[0])
    student.train()
    for _ep in range(int(epochs)):
        idx_perm = torch.randperm(n_tr, device=dev)
        for i in range(0, n_tr, int(batch_size)):
            b = idx_perm[i : i + int(batch_size)]
            zb = tr_zp[b]
            o0 = student(torch.cat([zb, tr_a[b, 0]], dim=-1))
            o1 = student(torch.cat([zb, tr_a[b, 1]], dim=-1))
            o2 = student(torch.cat([zb, tr_a[b, 2]], dim=-1))
            o3 = student(torch.cat([zb, tr_a[b, 3]], dim=-1))

            dz_pred = torch.cat(
                [o0[:, :proj_dim], o1[:, :proj_dim], o2[:, :proj_dim], o3[:, :proj_dim]],
                dim=0,
            )
            dz_targ = torch.cat([tr_dz[b, 0], tr_dz[b, 1], tr_dz[b, 2], tr_dz[b, 3]], dim=0)
            rs_pred = torch.cat(
                [
                    o0[:, proj_dim : proj_dim + 2],
                    o1[:, proj_dim : proj_dim + 2],
                    o2[:, proj_dim : proj_dim + 2],
                    o3[:, proj_dim : proj_dim + 2],
                ],
                dim=0,
            )
            rs_targ = torch.cat([tr_rs[b, 0], tr_rs[b, 1], tr_rs[b, 2], tr_rs[b, 3]], dim=0)

            targ_norm = torch.linalg.norm(dz_targ, dim=-1)
            pred_norm = torch.linalg.norm(dz_pred, dim=-1)
            act_mask = targ_norm > 0.05

            loss_dz = nn_f.mse_loss(dz_pred, dz_targ)
            if bool((~act_mask).any()):
                loss_quiet = nn_f.mse_loss(
                    dz_pred[~act_mask], dz_targ[~act_mask]
                ) * 10.0 + 0.05 * nn_f.l1_loss(pred_norm[~act_mask], targ_norm[~act_mask])
            else:
                loss_quiet = dz_pred.new_zeros(())
            loss_norm = nn_f.smooth_l1_loss(pred_norm, targ_norm)
            if bool(act_mask.any()):
                loss_cos = (
                    1.0
                    - nn_f.cosine_similarity(dz_pred[act_mask], dz_targ[act_mask], dim=-1).mean()
                )
            else:
                loss_cos = dz_pred.new_zeros(())

            loss_act_diff = nn_f.mse_loss(
                o0[:, :proj_dim] - o1[:, :proj_dim], tr_dz[b, 0] - tr_dz[b, 1]
            ) + 0.5 * nn_f.mse_loss(o0[:, :proj_dim] - o2[:, :proj_dim], tr_dz[b, 0] - tr_dz[b, 2])
            loss_click_diff = nn_f.mse_loss(
                o2[:, :proj_dim] - o3[:, :proj_dim], tr_dz[b, 2] - tr_dz[b, 3]
            ) + 0.1 * nn_f.mse_loss(
                o2[:, proj_dim : proj_dim + 2] - o3[:, proj_dim : proj_dim + 2],
                tr_rs[b, 2] - tr_rs[b, 3],
            )
            loss_rs = nn_f.smooth_l1_loss(rs_pred, rs_targ)
            loss = (
                loss_dz
                + loss_quiet
                + 0.1 * loss_norm
                + 0.15 * loss_cos
                + 1.0 * loss_act_diff
                + 4.0 * loss_click_diff
                + 0.05 * loss_rs
            )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
        sched.step()

    student.eval()
    with torch.no_grad():
        vo0 = student(torch.cat([va_zp, va_a[:, 0]], dim=-1))
        vo1 = student(torch.cat([va_zp, va_a[:, 1]], dim=-1))
        vo2 = student(torch.cat([va_zp, va_a[:, 2]], dim=-1))
        vo3 = student(torch.cat([va_zp, va_a[:, 3]], dim=-1))
        v_dz_pred = torch.cat([vo0[:, :proj_dim], vo1[:, :proj_dim]], dim=0)
        v_dz_targ = torch.cat([va_dz[:, 0], va_dz[:, 1]], dim=0)
        val_dz_mse = float(nn_f.mse_loss(v_dz_pred, v_dz_targ).item())
        val_dz_cos = float(nn_f.cosine_similarity(v_dz_pred, v_dz_targ, dim=-1).mean().item())
        val_r_mae = float(torch.abs(vo0[:, proj_dim] - va_rs[:, 0, 0]).mean().item())
        val_s_mae = float(torch.abs(vo0[:, proj_dim + 1] - va_rs[:, 0, 1]).mean().item())

        t_diff = torch.linalg.norm(va_dz[:, 0] - va_dz[:, 1], dim=-1)
        s_diff = torch.linalg.norm(vo0[:, :proj_dim] - vo1[:, :proj_dim], dim=-1)
        active_mask = t_diff > 0.05
        teacher_active_diff = (
            float(t_diff[active_mask].mean().item())
            if bool(active_mask.any())
            else float(t_diff.mean().item())
        )
        student_active_diff = (
            float(s_diff[active_mask].mean().item())
            if bool(active_mask.any())
            else float(s_diff.mean().item())
        )
        dz_active_mask = torch.linalg.norm(va_dz[:, 0], dim=-1) > 0.05
        val_active_cos = (
            float(
                nn_f.cosine_similarity(
                    vo0[dz_active_mask, :proj_dim], va_dz[dz_active_mask, 0], dim=-1
                )
                .mean()
                .item()
            )
            if bool(dz_active_mask.any())
            else val_dz_cos
        )
        val_quiet_s_norm = (
            float(torch.linalg.norm(vo0[~dz_active_mask, :proj_dim], dim=-1).mean().item())
            if bool((~dz_active_mask).any())
            else 0.0
        )
        val_quiet_t_norm = (
            float(torch.linalg.norm(va_dz[~dz_active_mask, 0], dim=-1).mean().item())
            if bool((~dz_active_mask).any())
            else 0.0
        )
        val_t_clk_diff = float(torch.linalg.norm(va_dz[:, 2] - va_dz[:, 3], dim=-1).mean().item())
        val_s_clk_diff = float(
            torch.linalg.norm(vo2[:, :proj_dim] - vo3[:, :proj_dim], dim=-1).mean().item()
        )

    student_cpu = student.cpu().eval()
    model.encoder.cpu()
    if getattr(model, "game_emb", None) is not None:
        model.game_emb.cpu()

    metrics = {
        "hidden_dim": int(hidden_dim),
        "train_states": int(len(train_states)),
        "val_states": int(len(val_states)),
        "train_pairs": int(len(train_states) * 4),
        "val_pairs": int(len(val_states) * 4),
        "epochs": int(epochs),
        "val_dz_mse": round(val_dz_mse, 6),
        "val_dz_cosine_sim": round(val_dz_cos, 6),
        "val_active_dz_cosine_sim": round(val_active_cos, 6),
        "val_collapsed_student_dz_norm_mean": round(val_quiet_s_norm, 6),
        "val_collapsed_teacher_dz_norm_mean": round(val_quiet_t_norm, 6),
        "val_reward_mae": round(val_r_mae, 4),
        "val_raw_sigma_mae": round(val_s_mae, 4),
        "teacher_active_action_diff_mean": round(teacher_active_diff, 4),
        "student_active_action_diff_mean": round(student_active_diff, 4),
        "val_teacher_click_diff_mean": round(val_t_clk_diff, 6),
        "val_student_click_diff_mean": round(val_s_clk_diff, 6),
        "active_val_states": int(active_mask.sum().item()),
    }

    if save_path is not None:
        sp = Path(save_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sd_np = {k: v.detach().cpu().numpy() for k, v in student_cpu.state_dict().items()}
        np.savez(sp, **sd_np)

    return {"student": student_cpu, "metrics": metrics}


def evaluate_teacher_conditioning_scope(
    model: Any,
    ckpt: dict[str, Any],
    student: Any,
    proj_matrix: Any,
    proj_mean: Any,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure teacher active vs collapsed games, ACTION6 click diff, and copy-last comparisons."""
    np = _need_numpy()
    torch, _, nn_f = _need_torch()

    buf_t = ckpt.get("buf_ids_t")
    buf_tp1 = ckpt.get("buf_ids_tp1")
    buf_a = ckpt.get("buf_a")
    buf_ax = ckpt.get("buf_ax")
    buf_ay = ckpt.get("buf_ay")
    buf_chg = ckpt.get("buf_chg")
    buf_games = ckpt.get("buf_games")
    if buf_t is None or buf_tp1 is None or buf_a is None:
        return {}

    n_buf = int(buf_t.shape[0])
    if buf_games is None:
        buf_games = [None] * n_buf
    chg_flags = (
        buf_chg.cpu().numpy().astype(bool) if buf_chg is not None else np.ones(n_buf, dtype=bool)
    )
    chg_idx = np.flatnonzero(chg_flags)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(int(seed))

    teacher = LeWMTransitionExportWrapper(model, latent_mode="exact").to(dev).eval()
    model.encoder.to(dev).eval()
    if getattr(model, "game_emb", None) is not None:
        model.game_emb.to(dev).eval()
    student_dev = student.to(dev).eval()

    p_t = torch.as_tensor(proj_matrix, dtype=torch.float32, device=dev)
    z_mean_t = torch.as_tensor(proj_mean, dtype=torch.float32, device=dev)
    proj_dim = int(p_t.shape[1])
    grid_sz = int(model.G)
    n_acts = int(model.A)
    click_idx = min(5, max(0, n_acts - 1))

    active_games: list[str] = []
    collapsed_games: list[str] = []
    unique_games = sorted({str(g) for g in buf_games if g is not None})

    try:
        with torch.no_grad():
            for g in unique_games:
                g_chg = [i for i in chg_idx.tolist() if buf_games[i] == g]
                if not g_chg:
                    g_chg = [i for i in range(n_buf) if buf_games[i] == g]
                sel = g_chg[: min(24, len(g_chg))]
                if not sel:
                    continue
                z_g = model.encoder(buf_t[sel].long().to(dev))
                if getattr(model, "game_emb", None) is not None:
                    slots = torch.tensor(
                        [model._game_slot(g)] * len(sel), dtype=torch.long, device=dev
                    )
                    gctx = model.game_emb(slots).detach().cpu().numpy()
                else:
                    gctx = np.zeros((len(sel), 16), dtype=np.float32)
                a_dzs = []
                for act_i in range(n_acts):
                    a_vec = torch.from_numpy(
                        pack_lewm_actions([act_i] * len(sel), game_ctx=gctx, grid_size=grid_sz)
                    ).to(dev)
                    out_t = teacher(torch.cat([z_g, a_vec], dim=-1))
                    a_dzs.append(out_t[:, : int(model.D)])
                stack = torch.stack(a_dzs, dim=0)
                act_diff = float((stack - stack.mean(0, keepdim=True)).norm(dim=-1).mean().item())
                dz_norm = float(stack.norm(dim=-1).mean().item())
                if act_diff > 0.05 or dz_norm > 0.05:
                    active_games.append(g)
                else:
                    collapsed_games.append(g)

            active_set = set(active_games)
            active_chg_count = sum(1 for i in chg_idx.tolist() if str(buf_games[i]) in active_set)
            active_chg_ratio = (active_chg_count / len(chg_idx)) if len(chg_idx) > 0 else 0.0

            # ACTION6(x, y) click sensitivity check
            clk_pool = chg_idx if len(chg_idx) > 0 else np.arange(n_buf)
            clk_sel = rng.choice(clk_pool, size=min(256, len(clk_pool)), replace=False)
            z_c = model.encoder(buf_t[clk_sel].long().to(dev))
            z_c_proj = (z_c - z_mean_t.unsqueeze(0)) @ p_t
            if getattr(model, "game_emb", None) is not None:
                slots_c = torch.tensor(
                    [model._game_slot(buf_games[int(i)]) for i in clk_sel],
                    dtype=torch.long,
                    device=dev,
                )
                gctx_c = model.game_emb(slots_c).detach().cpu().numpy()
            else:
                gctx_c = np.zeros((len(clk_sel), 16), dtype=np.float32)
            xy1 = [(min(5, grid_sz - 1), min(5, grid_sz - 1))] * len(clk_sel)
            xy2 = [(min(55, grid_sz - 1), min(55, grid_sz - 1))] * len(clk_sel)
            a_c1 = torch.from_numpy(
                pack_lewm_actions(
                    [click_idx] * len(clk_sel), game_ctx=gctx_c, click_xy=xy1, grid_size=grid_sz
                )
            ).to(dev)
            a_c2 = torch.from_numpy(
                pack_lewm_actions(
                    [click_idx] * len(clk_sel), game_ctx=gctx_c, click_xy=xy2, grid_size=grid_sz
                )
            ).to(dev)
            t_clk1 = teacher(torch.cat([z_c, a_c1], dim=-1))[:, : int(model.D)] @ p_t
            t_clk2 = teacher(torch.cat([z_c, a_c2], dim=-1))[:, : int(model.D)] @ p_t
            s_clk1 = student_dev(torch.cat([z_c_proj, a_c1], dim=-1))[:, :proj_dim]
            s_clk2 = student_dev(torch.cat([z_c_proj, a_c2], dim=-1))[:, :proj_dim]
            t_clk_diff = torch.linalg.norm(t_clk1 - t_clk2, dim=-1)
            s_clk_diff = torch.linalg.norm(s_clk1 - s_clk2, dim=-1)

            def _eval_split(indices: Any) -> dict[str, Any]:
                idx_arr = np.asarray(indices, dtype=np.int64)
                if len(idx_arr) == 0:
                    return {}
                zt_list, ztp1_list = [], []
                for k in range(0, len(idx_arr), 256):
                    sub = idx_arr[k : k + 256]
                    zt_list.append(model.encoder(buf_t[sub].long().to(dev)))
                    ztp1_list.append(model.encoder(buf_tp1[sub].long().to(dev)))
                zt = torch.cat(zt_list, dim=0)
                ztp1 = torch.cat(ztp1_list, dim=0)
                gt_dz_p = (ztp1 - zt) @ p_t
                zp = (zt - z_mean_t.unsqueeze(0)) @ p_t
                if getattr(model, "game_emb", None) is not None:
                    sl = torch.tensor(
                        [model._game_slot(buf_games[int(i)]) for i in idx_arr],
                        dtype=torch.long,
                        device=dev,
                    )
                    gc = model.game_emb(sl).detach().cpu().numpy()
                else:
                    gc = np.zeros((len(idx_arr), 16), dtype=np.float32)
                if buf_ax is not None and buf_ay is not None:
                    c_xy = np.stack(
                        [[int(buf_ax[int(i)]), int(buf_ay[int(i)])] for i in idx_arr], 0
                    ).astype(np.float32)
                else:
                    c_xy = np.full((len(idx_arr), 2), -1.0, dtype=np.float32)
                act_v = torch.from_numpy(
                    pack_lewm_actions(
                        buf_a[idx_arr].cpu().numpy(), game_ctx=gc, click_xy=c_xy, grid_size=grid_sz
                    )
                ).to(dev)
                t_out = []
                for k in range(0, len(idx_arr), 256):
                    t_out.append(
                        teacher(torch.cat([zt[k : k + 256], act_v[k : k + 256]], dim=-1))[
                            :, : int(model.D)
                        ]
                        @ p_t
                    )
                t_dz_p = torch.cat(t_out, dim=0)
                s_dz_p = student_dev(torch.cat([zp, act_v], dim=-1))[:, :proj_dim]

                cl_mse = float(nn_f.mse_loss(torch.zeros_like(gt_dz_p), gt_dz_p).item())
                t_gt_mse = float(nn_f.mse_loss(t_dz_p, gt_dz_p).item())
                s_gt_mse = float(nn_f.mse_loss(s_dz_p, gt_dz_p).item())
                st_mse = float(nn_f.mse_loss(s_dz_p, t_dz_p).item())
                st_cos = float(nn_f.cosine_similarity(s_dz_p, t_dz_p, dim=-1).mean().item())
                return {
                    "n_samples": int(len(idx_arr)),
                    "copy_last_gt_mse": round(cl_mse, 6),
                    "teacher_gt_mse": round(t_gt_mse, 6),
                    "student_gt_mse": round(s_gt_mse, 6),
                    "student_beats_copy_last": bool(s_gt_mse < cl_mse),
                    "student_vs_teacher_dz_mse": round(st_mse, 6),
                    "student_vs_teacher_dz_cos": round(st_cos, 6),
                    "teacher_dz_norm_mean": round(
                        float(torch.linalg.norm(t_dz_p, dim=-1).mean().item()), 6
                    ),
                    "student_dz_norm_mean": round(
                        float(torch.linalg.norm(s_dz_p, dim=-1).mean().item()), 6
                    ),
                }

            act_pool = np.array(
                [i for i in chg_idx.tolist() if str(buf_games[i]) in active_set], dtype=np.int64
            )
            col_pool = np.array(
                [i for i in chg_idx.tolist() if str(buf_games[i]) not in active_set], dtype=np.int64
            )
            act_eval = (
                rng.choice(act_pool, size=min(512, len(act_pool)), replace=False)
                if len(act_pool) > 0
                else np.array([], dtype=np.int64)
            )
            col_eval = (
                rng.choice(col_pool, size=min(512, len(col_pool)), replace=False)
                if len(col_pool) > 0
                else np.array([], dtype=np.int64)
            )
            full_eval = rng.choice(n_buf, size=min(1024, n_buf), replace=False)
            tail_eval = chg_idx[-64:] if len(chg_idx) > 0 else np.arange(min(64, n_buf))

            return {
                "total_buffer_transitions": int(n_buf),
                "total_games": int(len(unique_games)),
                "active_games": active_games,
                "active_game_count": int(len(active_games)),
                "collapsed_game_count": int(len(collapsed_games)),
                "active_chg_state_ratio": round(float(active_chg_ratio), 4),
                "teacher_action6_xy_diff_mean": round(float(t_clk_diff.mean().item()), 6),
                "teacher_action6_xy_diff_max": round(float(t_clk_diff.max().item()), 6),
                "student_action6_xy_diff_mean": round(float(s_clk_diff.mean().item()), 6),
                "student_action6_xy_diff_max": round(float(s_clk_diff.max().item()), 6),
                "splits": {
                    "active_games": _eval_split(act_eval),
                    "collapsed_games": _eval_split(col_eval),
                    "full_buffer": _eval_split(full_eval),
                    "late_chg_tail": _eval_split(tail_eval),
                },
                "plane1_http_rollout_schema": {
                    "endpoint": "/v1/worldmodel/rollout",
                    "initial_latent_key": "z_init",
                    "actions_key": "actions",
                    "note": "Pass z_init (not z_0); omitted z_init defaults to zeros.",
                },
            }
    finally:
        student.cpu()
        model.encoder.cpu()
        if getattr(model, "game_emb", None) is not None:
            model.game_emb.cpu()


class LeWMEncoderExportWrapper:
    """Factory returning an ONNX-exportable ``nn.Module`` for ``_SpatialEncoder``."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        enc_cls, _, _ = _build_wrappers()
        return enc_cls(*args, **kwargs)


class LeWMTransitionExportWrapper:
    """Factory returning an ONNX-exportable ``nn.Module`` for ``_SpatialPredictor`` + heads."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        _, tr_cls, _ = _build_wrappers()
        return tr_cls(*args, **kwargs)


def export_lewm_onnx(
    model: Any,
    out_dir: str | Path,
    *,
    latent_mode: str = "exact",
    proj_matrix: Any = None,
    proj_mean: Any = None,
    opset_version: int = 17,
    transition_name: str = "transition.onnx",
    encoder_name: str = "encoder.onnx",
    export_encoder: bool = True,
    novelty_w: float = 1.0,
    change_w: float = 1.0,
    value_w: float = 0.1,
) -> dict[str, Any]:
    """Export LeWM transition (and optional encoder) modules to ONNX and validate them."""
    torch, _, _ = _need_torch()
    onnx = _need_onnx()

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    tr_wrapper = LeWMTransitionExportWrapper(
        model,
        latent_mode=latent_mode,
        proj_matrix=proj_matrix,
        proj_mean=proj_mean,
        novelty_w=novelty_w,
        change_w=change_w,
        value_w=value_w,
    )
    tr_wrapper.cpu().eval()

    d_awwm = int(tr_wrapper.latent_dim)
    dummy_za = torch.zeros(2, d_awwm + ACTION_DIM, dtype=torch.float32)
    dummy_za[:, d_awwm] = 1.0
    dummy_za[:, d_awwm + 23 : d_awwm + 25] = -1.0

    tr_path = out_p / transition_name
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        torch.onnx.export(
            tr_wrapper,
            (dummy_za,),
            str(tr_path),
            dynamo=False,
            opset_version=int(opset_version),
            do_constant_folding=True,
            input_names=["za"],
            output_names=["transition_out"],
            dynamic_axes={"za": {0: "batch"}, "transition_out": {0: "batch"}},
        )
    onnx.checker.check_model(str(tr_path))

    result: dict[str, Any] = {
        "latent_mode": latent_mode,
        "latent_dim": d_awwm,
        "raw_dim": int(model.D),
        "action_dim": ACTION_DIM,
        "transition_onnx": str(tr_path),
        "transition_sha256": sha256_file(tr_path),
        "transition_bytes": tr_path.stat().st_size,
        "transition_wrapper": tr_wrapper,
    }

    if export_encoder:
        enc_wrapper = LeWMEncoderExportWrapper(
            model,
            latent_mode=latent_mode,
            proj_matrix=proj_matrix,
            proj_mean=proj_mean,
        )
        enc_wrapper.cpu().eval()
        dummy_grid = torch.zeros(2, int(model.G), int(model.G), dtype=torch.long)
        enc_path = out_p / encoder_name
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            torch.onnx.export(
                enc_wrapper,
                (dummy_grid,),
                str(enc_path),
                dynamo=False,
                opset_version=int(opset_version),
                do_constant_folding=True,
                input_names=["grid"],
                output_names=["z"],
                dynamic_axes={"grid": {0: "batch"}, "z": {0: "batch"}},
            )
        onnx.checker.check_model(str(enc_path))
        result["encoder_onnx"] = str(enc_path)
        result["encoder_sha256"] = sha256_file(enc_path)
        result["encoder_bytes"] = enc_path.stat().st_size
        result["encoder_wrapper"] = enc_wrapper

    return result


def verify_onnx_parity(
    wrapper: Any,
    onnx_path: str | Path,
    sample_inputs: list[tuple[str, Any]],
    *,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Compare PyTorch wrapper output against ONNXRuntime CPUExecutionProvider."""
    np = _need_numpy()
    torch, _, _ = _need_torch()
    ort = _need_ort()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_abs = 0.0
    mean_abs_list: list[float] = []
    shapes: list[list[int]] = []

    wrapper.cpu().eval()
    with torch.no_grad():
        for in_name, arr in sample_inputs:
            np_in = np.asarray(arr)
            t_in = torch.from_numpy(np_in)
            pt_out = wrapper(t_in).detach().cpu().numpy()
            ort_out = sess.run(None, {in_name: np_in})[0]
            if pt_out.shape != ort_out.shape:
                raise AssertionError(
                    f"Shape mismatch: PyTorch {pt_out.shape} vs ORT {ort_out.shape}"
                )
            diff = np.abs(pt_out - ort_out)
            max_abs = max(max_abs, float(diff.max()))
            mean_abs_list.append(float(diff.mean()))
            shapes.append(list(ort_out.shape))

    if max_abs > float(atol):
        raise AssertionError(f"ONNX parity failed: max_abs={max_abs:.6g} > atol={atol}")

    return {
        "ok": True,
        "onnx_path": str(onnx_path),
        "max_abs_diff": max_abs,
        "mean_abs_diff": float(sum(mean_abs_list) / max(1, len(mean_abs_list))),
        "shapes": shapes,
    }


def build_trt_engine(
    onnx_path: str | Path,
    engine_path: str | Path,
    *,
    input_dim: int,
    min_batch: int = 1,
    opt_batch: int = 1024,
    max_batch: int = 1024,
    workspace_mb: int = 512,
    fp16: bool = True,
    trtexec_bin: str = _DEFAULT_TRTEXEC,
    trt_lib_dir: str = _DEFAULT_TRT_LIB_DIR,
) -> dict[str, Any]:
    """Compile an ONNX transition graph into a TensorRT ``.engine`` via ``trtexec``."""
    onnx_p = Path(onnx_path)
    eng_p = Path(engine_path)
    eng_p.parent.mkdir(parents=True, exist_ok=True)
    if not onnx_p.is_file():
        raise FileNotFoundError(f"ONNX file not found: {onnx_p}")
    if not Path(trtexec_bin).is_file():
        raise FileNotFoundError(f"trtexec binary not found: {trtexec_bin}")

    cmd = [
        str(trtexec_bin),
        f"--onnx={onnx_p}",
        f"--saveEngine={eng_p}",
        f"--minShapes=za:{int(min_batch)}x{int(input_dim)}",
        f"--optShapes=za:{int(opt_batch)}x{int(input_dim)}",
        f"--maxShapes=za:{int(max_batch)}x{int(input_dim)}",
        f"--memPoolSize=workspace:{int(workspace_mb)}M",
    ]
    if fp16:
        cmd.append("--fp16")

    env = os.environ.copy()
    ld_parts = [trt_lib_dir, _DEFAULT_WSL_LIB_DIR]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(p for p in ld_parts if p)

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0 or not eng_p.is_file():
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-40:])
        raise RuntimeError(f"trtexec failed (rc={proc.returncode}):\n{tail}")

    return {
        "ok": True,
        "engine_path": str(eng_p),
        "engine_bytes": eng_p.stat().st_size,
        "elapsed_s": round(dt, 3),
        "fp16": bool(fp16),
        "command": cmd,
    }


def export_lewm_checkpoint(
    ckpt_path: str | Path,
    out_dir: str | Path,
    *,
    plan_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    latent_mode: str = "exact",
    proj_dim: int = 256,
    max_batch: int = 1024,
    max_horizon: int = 20,
    latent_clip: float | None = None,
    gamma: float = 0.99,
    sigma_min: float = 1e-4,
    sigma_max: float = 10.0,
    fp16: bool = True,
    build_trt: bool = False,
    trtexec_bin: str = _DEFAULT_TRTEXEC,
    trt_lib_dir: str = _DEFAULT_TRT_LIB_DIR,
    verify_ort: bool = True,
    opset_version: int = 17,
) -> dict[str, Any]:
    """End-to-end export of a ``lewm-v3`` checkpoint to ONNX, optional TRT, and manifest."""
    np = _need_numpy()
    eff_latent_clip = resolve_latent_clip(latent_mode, latent_clip)
    model, ckpt = load_lewm_for_export(ckpt_path, device="cpu")
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    proj_matrix = None
    proj_mean = None
    proj_metrics: dict[str, Any] = {}
    bridge_file: str | None = None

    distill_metrics: dict[str, Any] = {}
    distill_file: str | None = None
    student_wrapper = None
    conditioning_scope: dict[str, Any] | None = None

    if latent_mode in ("projected", "projected_mlp"):
        buf_grids = ckpt.get("buf_ids_t")
        if buf_grids is None or int(buf_grids.shape[0]) < 2:
            raise ValueError("Projected mode requires buf_ids_t in checkpoint")
        bridge_path = out_p / "projection_bridge.npz"
        svd_res = fit_svd_projection(
            model,
            buf_grids,
            proj_dim=proj_dim,
            save_path=bridge_path,
        )
        proj_matrix = svd_res["proj_matrix"]
        proj_mean = svd_res["proj_mean"]
        proj_metrics = svd_res["metrics"]
        bridge_file = str(bridge_path)

    if latent_mode == "projected_mlp":
        torch, _, _ = _need_torch()
        onnx = _need_onnx()
        dyn_path = out_p / "projected_dynamics.npz"
        dist_res = distill_projected_dynamics(
            model,
            ckpt,
            proj_matrix,
            proj_mean,
            save_path=dyn_path,
        )
        student_wrapper = dist_res["student"].cpu().eval()
        distill_metrics = dist_res["metrics"]
        distill_file = str(dyn_path)
        conditioning_scope = evaluate_teacher_conditioning_scope(
            model, ckpt, student_wrapper, proj_matrix, proj_mean
        )

        tr_path = out_p / "transition_projected.onnx"
        dummy_za = torch.zeros(2, int(proj_dim) + ACTION_DIM, dtype=torch.float32)
        dummy_za[:, int(proj_dim)] = 1.0
        dummy_za[:, int(proj_dim) + 23 : int(proj_dim) + 25] = -1.0
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            torch.onnx.export(
                student_wrapper,
                (dummy_za,),
                str(tr_path),
                dynamo=False,
                opset_version=int(opset_version),
                do_constant_folding=True,
                input_names=["za"],
                output_names=["transition_out"],
                dynamic_axes={"za": {0: "batch"}, "transition_out": {0: "batch"}},
            )
        onnx.checker.check_model(str(tr_path))

        enc_wrapper = LeWMEncoderExportWrapper(
            model,
            latent_mode="projected",
            proj_matrix=proj_matrix,
            proj_mean=proj_mean,
        )
        enc_wrapper.cpu().eval()
        enc_path = out_p / "encoder.onnx"
        dummy_grid = torch.zeros(2, int(model.G), int(model.G), dtype=torch.long)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            torch.onnx.export(
                enc_wrapper,
                (dummy_grid,),
                str(enc_path),
                dynamo=False,
                opset_version=int(opset_version),
                do_constant_folding=True,
                input_names=["grid"],
                output_names=["z"],
                dynamic_axes={"grid": {0: "batch"}, "z": {0: "batch"}},
            )
        onnx.checker.check_model(str(enc_path))
        onnx_res = {
            "latent_mode": latent_mode,
            "latent_dim": int(proj_dim),
            "raw_dim": int(model.D),
            "action_dim": ACTION_DIM,
            "transition_onnx": str(tr_path),
            "transition_sha256": sha256_file(tr_path),
            "transition_bytes": tr_path.stat().st_size,
            "transition_wrapper": student_wrapper,
            "encoder_onnx": str(enc_path),
            "encoder_sha256": sha256_file(enc_path),
            "encoder_bytes": enc_path.stat().st_size,
            "encoder_wrapper": enc_wrapper,
        }
    else:
        tr_name = f"transition_{latent_mode}.onnx"
        onnx_res = export_lewm_onnx(
            model,
            out_p,
            latent_mode=latent_mode,
            proj_matrix=proj_matrix,
            proj_mean=proj_mean,
            opset_version=opset_version,
            transition_name=tr_name,
            encoder_name=f"encoder_{latent_mode}.onnx",
            export_encoder=True,
        )

    ort_parity: dict[str, Any] = {}
    if verify_ort:
        rng = np.random.default_rng(7)
        grid_sample = rng.integers(
            0, int(model.C), size=(2, int(model.G), int(model.G)), dtype=np.int64
        )
        enc_parity = verify_onnx_parity(
            onnx_res["encoder_wrapper"],
            onnx_res["encoder_onnx"],
            [("grid", grid_sample)],
        )
        z_in = (
            onnx_res["encoder_wrapper"](_need_torch()[0].from_numpy(grid_sample)).detach().numpy()
        )
        act_no_click = pack_lewm_actions([0, 2], grid_size=int(model.G))
        act_click = pack_lewm_actions([5, 5], click_xy=[(12, 20), (3, 45)], grid_size=int(model.G))
        za_1 = np.concatenate([z_in, act_no_click], axis=-1).astype(np.float32)
        za_2 = np.concatenate([z_in, act_click], axis=-1).astype(np.float32)
        tr_parity = verify_onnx_parity(
            onnx_res["transition_wrapper"],
            onnx_res["transition_onnx"],
            [("za", za_1[:1]), ("za", za_2)],
        )
        ort_parity = {"encoder": enc_parity, "transition": tr_parity}

    d_awwm = int(onnx_res["latent_dim"])
    artifacts: dict[str, Any] = {
        "transition_onnx": onnx_res["transition_onnx"],
        "transition_onnx_sha256": onnx_res["transition_sha256"],
        "encoder_onnx": onnx_res["encoder_onnx"],
        "encoder_onnx_sha256": onnx_res["encoder_sha256"],
    }
    if bridge_file is not None:
        artifacts["projection_bridge"] = bridge_file
        artifacts["projection_bridge_sha256"] = sha256_file(bridge_file)

    game_slots = ckpt.get("game_slots") or {}
    if getattr(model, "game_emb", None) is not None:
        ge_path = out_p / "game_emb.npz"
        np.savez(
            ge_path,
            weight=model.game_emb.weight.detach().cpu().numpy().astype(np.float32),
            slots_json=np.array(json.dumps(dict(game_slots))),
        )
        artifacts["game_emb"] = str(ge_path)

    plan_sha = ""
    hdr_info: dict[str, Any] = {}
    if build_trt:
        eng_path = out_p / f"transition_{latent_mode}.engine"
        trt_res = build_trt_engine(
            onnx_res["transition_onnx"],
            eng_path,
            input_dim=d_awwm + ACTION_DIM,
            min_batch=1,
            opt_batch=max_batch,
            max_batch=max_batch,
            fp16=fp16,
            trtexec_bin=trtexec_bin,
            trt_lib_dir=trt_lib_dir,
        )
        artifacts["transition_engine"] = str(eng_path)
        artifacts["trt_build"] = trt_res
        if plan_path is not None:
            pack_res = pack_awwm_bundle(
                plan_path,
                transition_bytes=eng_path.read_bytes(),
                max_batch=max_batch,
                latent_dim=d_awwm,
                action_dim=ACTION_DIM,
                max_horizon=max_horizon,
                arch_flags=AWWM_ARCH_JEPA,
                flags=AWWM_FLAG_RESIDUAL_Z,
                gamma=gamma,
                sigma_min=sigma_min,
                sigma_max=sigma_max,
                latent_clip=eff_latent_clip,
            )
            plan_sha = pack_res["sha256"]
            hdr_info = read_awwm_header(plan_path)
            artifacts["plan_path"] = str(plan_path)

    bridge_info: dict[str, Any]
    if latent_mode == "exact":
        bridge_info = {
            "mode": "exact",
            "raw_dim": int(model.D),
            "spatial_shape": [int(model.Dch), int(model.Gh), int(model.Gw)],
            "awwm_dim": d_awwm,
        }
    else:
        bridge_info = {
            "mode": "projected_svd_mlp" if latent_mode == "projected_mlp" else "projected_svd",
            "raw_dim": int(model.D),
            "spatial_shape": [int(model.Dch), int(model.Gh), int(model.Gw)],
            "awwm_dim": d_awwm,
            "weights_file": bridge_file,
            "reconstruction_formula": "z_raw = z_mean + z_proj @ proj_matrix.T",
            "metrics": proj_metrics,
        }
        if distill_file is not None:
            artifacts["projected_dynamics"] = distill_file
            artifacts["projected_dynamics_sha256"] = sha256_file(distill_file)
            bridge_info["distillation"] = distill_metrics

    ckpt_cfg = ckpt.get("config", {})
    manifest = build_export_manifest(
        latent_dim=d_awwm,
        action_dim=ACTION_DIM,
        max_batch=max_batch,
        max_horizon=max_horizon,
        arch="jepa",
        flags=AWWM_FLAG_RESIDUAL_Z,
        latent_clip=eff_latent_clip,
        gamma=gamma,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        action_layout=ACTION_LAYOUT,
        latent_projection_bridge=bridge_info,
        sha256=plan_sha or onnx_res["transition_sha256"],
        source_checkpoint={
            "format": ckpt.get("format", "lewm-v3"),
            "step": int(ckpt.get("step", 0) or 0),
            "total_seen": int(ckpt.get("total_seen", 0) or 0),
            "G": int(ckpt_cfg.get("G", model.G)),
            "Dch": int(ckpt_cfg.get("Dch", model.Dch)),
            "Gh": int(ckpt_cfg.get("Gh", model.Gh)),
            "Gw": int(ckpt_cfg.get("Gw", model.Gw)),
            "n_game_slots": len(game_slots),
        },
        awwm_header=hdr_info,
        artifacts=artifacts,
        benchmarks={"ort_parity": ort_parity} if ort_parity else {},
        teacher_conditioning_scope=conditioning_scope,
    )

    if manifest_path is not None:
        write_export_manifest(manifest_path, manifest)

    return {
        "ok": True,
        "manifest": manifest,
        "onnx": {k: v for k, v in onnx_res.items() if not k.endswith("_wrapper")},
        "ort_parity": ort_parity,
        "projection_metrics": proj_metrics,
    }
