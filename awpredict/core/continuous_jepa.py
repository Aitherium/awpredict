"""Continuous-state / continuous-action JEPA world model for ``awpredict``.

Conforms to ``awpredict.contracts.WorldModel`` (``ok``, ``observe``, ``encode``,
``predict``, ``surprise``, ``train_step``, ``plan``, ``save``, ``load``) and
exposes ``lr``, ``sig_lambda``, and ``_opt`` for ``OnlineLRController``.

All ``torch`` and ``numpy`` imports are deferred until instantiation or method
execution so importing this module leaves ``sys.modules`` clean.
"""

from __future__ import annotations

import collections
import importlib.util
import math
import os
import random
from typing import Any, Deque, Dict, List, Optional, Tuple


class ContinuousJEPAWorldModel:
    """Residual-MLP JEPA + Epps-Pulley SIGReg + continuous Gaussian CEM planner."""

    ok: bool = False

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        sig_lambda: float = 0.1,
        sig_m: int = 128,
        sig_t: int = 20,
        lr: float = 3e-4,
        batch_size: int = 64,
        buffer_size: int = 10000,
        cem_horizon: int = 10,
        cem_iters: int = 15,
        cem_samples: int = 256,
        cem_elites: int = 32,
        action_low: float = -1.0,
        action_high: float = 1.0,
        device: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.sig_lambda = float(sig_lambda)
        self.sig_m = int(sig_m)
        self.sig_t = int(sig_t)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.buffer_size = int(buffer_size)
        self.cem_horizon = int(cem_horizon)
        self.cem_iters = int(cem_iters)
        self.cem_samples = int(cem_samples)
        self.cem_elites = int(cem_elites)
        self.action_low = float(action_low)
        self.action_high = float(action_high)
        self.seed = int(seed)
        self._requested_device = device

        self._rng = random.Random(self.seed)
        self._buf: Deque[Tuple[List[float], List[float], List[float]]] = collections.deque(
            maxlen=self.buffer_size
        )
        self.step: int = 0
        self.ok: bool = False
        self.device: Any = None
        self.encoder: Any = None
        self.predictor: Any = None
        self._opt: Any = None
        self._sig_dirs: Any = None
        self._sig_t: Any = None

        self._ensure_torch_ready()

    def _ensure_torch_ready(self) -> bool:
        if self.ok and self.encoder is not None:
            return True
        if importlib.util.find_spec("torch") is None:
            self.ok = False
            return False

        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        if self._requested_device:
            self.device = torch.device(self._requested_device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.encoder = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
        ).to(self.device)

        self.predictor = nn.Sequential(
            nn.Linear(self.latent_dim + self.action_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
        ).to(self.device)

        params = list(self.encoder.parameters()) + list(self.predictor.parameters())
        self._opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-4)

        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        dirs = torch.randn(self.latent_dim, self.sig_m, generator=gen)
        dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-8)
        self._sig_dirs = dirs.to(self.device)
        self._sig_t = torch.linspace(0.2, 3.0, self.sig_t, device=self.device)
        self.ok = True
        return True

    def _to_vec(self, x: Any, expected_dim: int) -> Optional[List[float]]:
        if x is None:
            return None
        if hasattr(x, "detach") and callable(x.detach):
            x = x.detach().cpu().tolist()
        elif hasattr(x, "tolist") and callable(x.tolist):
            x = x.tolist()
        if isinstance(x, (int, float)):
            vec = [float(x)]
        elif isinstance(x, (list, tuple)):
            if x and isinstance(x[0], (list, tuple)):
                return None
            try:
                vec = [float(v) for v in x]
            except (TypeError, ValueError):
                return None
        else:
            return None
        if len(vec) != expected_dim:
            return None
        if not all(math.isfinite(v) for v in vec):
            return None
        return vec

    def _to_batch_tensor(self, x: Any, expected_dim: int) -> Tuple[Any, bool]:
        import torch

        if torch.is_tensor(x):
            t = x.to(device=self.device, dtype=torch.float32)
            if t.ndim == 1 and t.shape[0] == expected_dim and torch.isfinite(t).all():
                return t.unsqueeze(0), True
            if (
                t.ndim == 2
                and t.shape[0] > 0
                and t.shape[1] == expected_dim
                and torch.isfinite(t).all()
            ):
                return t, False
            return None, False
        if hasattr(x, "tolist") and callable(x.tolist):
            x = x.tolist()
        if isinstance(x, (list, tuple)) and x:
            if isinstance(x[0], (list, tuple)):
                rows = [self._to_vec(row, expected_dim) for row in x]
                if any(r is None for r in rows):
                    return None, False
                return torch.tensor(rows, device=self.device, dtype=torch.float32), False
            vec = self._to_vec(x, expected_dim)
            if vec is not None:
                return torch.tensor([vec], device=self.device, dtype=torch.float32), True
        return None, False

    def observe(
        self,
        obs: Any,
        action: Any,
        next_obs: Any,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        del args, kwargs
        if not self.ok:
            return False
        o = self._to_vec(obs, self.obs_dim)
        a = self._to_vec(action, self.action_dim)
        no = self._to_vec(next_obs, self.obs_dim)
        if o is None or a is None or no is None:
            return False
        self._buf.append((o, a, no))
        return True

    def encode(self, obs: Any, cond: Any = None) -> Any:
        del cond
        if not self.ok:
            return None
        import torch

        t, squeeze = self._to_batch_tensor(obs, self.obs_dim)
        if t is None:
            return None
        was_training = self.encoder.training
        self.encoder.eval()
        with torch.no_grad():
            z = self.encoder(t)
        if was_training:
            self.encoder.train()
        return z.squeeze(0) if squeeze else z

    def predict(self, z: Any, action: Any, **kwargs: Any) -> Any:
        del kwargs
        if not self.ok or z is None:
            return None
        import torch

        z_t, z_sq = self._to_batch_tensor(z, self.latent_dim)
        a_t, a_sq = self._to_batch_tensor(action, self.action_dim)
        if z_t is None or a_t is None:
            return None
        if a_t.shape[0] == 1 and z_t.shape[0] > 1:
            a_t = a_t.expand(z_t.shape[0], -1)
        elif z_t.shape[0] != a_t.shape[0]:
            return None
        was_training = self.predictor.training
        self.predictor.eval()
        with torch.no_grad():
            dz = self.predictor(torch.cat([z_t, a_t], dim=-1))
            z_hat = z_t + dz
        if was_training:
            self.predictor.train()
        return z_hat.squeeze(0) if (z_sq and a_sq) else z_hat

    def _sigreg(self, z: Any) -> Any:
        import torch

        if z.shape[0] < 2:
            return z.new_zeros(())
        mean = z.mean(dim=0, keepdim=True)
        std = z.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-6)
        zn = (z - mean) / std
        proj = zn @ self._sig_dirs  # [N, M]
        angles = proj.unsqueeze(-1) * self._sig_t.view(1, 1, -1)  # [N, M, T]
        cos_mean = angles.cos().mean(dim=0)
        sin_mean = angles.sin().mean(dim=0)
        ecf_sq = cos_mean * cos_mean + sin_mean * sin_mean
        gcf_sq = torch.exp(-(self._sig_t ** 2)).view(1, -1)
        return ((ecf_sq - gcf_sq) ** 2).mean()

    def surprise(
        self,
        obs: Any,
        action: Any,
        next_obs: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Optional[float]:
        del args, kwargs
        if not self.ok:
            return None
        import torch
        import torch.nn.functional as nn_f

        o_t, _ = self._to_batch_tensor(obs, self.obs_dim)
        a_t, _ = self._to_batch_tensor(action, self.action_dim)
        no_t, _ = self._to_batch_tensor(next_obs, self.obs_dim)
        if o_t is None or a_t is None or no_t is None:
            return None
        with torch.no_grad():
            self.encoder.eval()
            self.predictor.eval()
            z0 = self.encoder(o_t)
            z1 = self.encoder(no_t)
            z_hat = z0 + self.predictor(torch.cat([z0, a_t], dim=-1))
            err = float(nn_f.mse_loss(z_hat, z1).item())
        return err

    def train_step(
        self,
        batch_size: Optional[int] = None,
        steps: int = 1,
        **kwargs: Any,
    ) -> Optional[Dict[str, Any]]:
        del kwargs
        if not self.ok or len(self._buf) < 2:
            return None
        import torch
        import torch.nn.functional as nn_f

        bs = min(int(batch_size or self.batch_size), len(self._buf))
        if bs < 2:
            return None

        self.encoder.train()
        self.predictor.train()
        buf_list = list(self._buf)
        last_loss = 0.0
        last_mse = 0.0
        last_sig = 0.0

        for _ in range(max(1, int(steps))):
            batch = (
                self._rng.sample(buf_list, bs)
                if bs < len(buf_list)
                else buf_list
            )
            obs_b = torch.tensor([b[0] for b in batch], device=self.device, dtype=torch.float32)
            act_b = torch.tensor([b[1] for b in batch], device=self.device, dtype=torch.float32)
            nxt_b = torch.tensor([b[2] for b in batch], device=self.device, dtype=torch.float32)

            z0 = self.encoder(obs_b)
            z1 = self.encoder(nxt_b)
            z_hat = z0 + self.predictor(torch.cat([z0, act_b], dim=-1))

            mse = nn_f.mse_loss(z_hat, z1)
            sig = self._sigreg(torch.cat([z0, z1], dim=0))
            loss = mse + self.sig_lambda * sig

            self._opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.encoder.parameters()) + list(self.predictor.parameters()),
                1.0,
            )
            self._opt.step()
            self.step += 1
            last_loss = float(loss.item())
            last_mse = float(mse.item())
            last_sig = float(sig.item())

        return {
            "loss": last_loss,
            "mse": last_mse,
            "sigreg": last_sig,
            "step": self.step,
        }

    def plan(
        self,
        obs: Any,
        goal: Any = None,
        horizon: Optional[int] = None,
        iters: Optional[int] = None,
        samples: Optional[int] = None,
        elites: Optional[int] = None,
        action_low: Optional[float] = None,
        action_high: Optional[float] = None,
        **kwargs: Any,
    ) -> List[List[float]]:
        del kwargs
        if not self.ok or goal is None:
            return []
        import torch

        z0 = self.encode(obs)
        zg = self.encode(goal)
        if z0 is None or zg is None:
            return []

        h_steps = max(1, int(horizon or self.cem_horizon))
        n_iters = max(1, int(iters or self.cem_iters))
        n_samples = max(8, int(samples or self.cem_samples))
        k_elites = max(2, min(n_samples, int(elites or self.cem_elites)))
        lo = self.action_low if action_low is None else float(action_low)
        hi = self.action_high if action_high is None else float(action_high)

        mean = torch.zeros(h_steps, self.action_dim, device=self.device, dtype=torch.float32)
        std = torch.full(
            (h_steps, self.action_dim),
            max(1e-3, (hi - lo) * 0.5),
            device=self.device,
            dtype=torch.float32,
        )
        z_goal_b = zg.unsqueeze(0).expand(n_samples, -1)

        self.predictor.eval()
        with torch.no_grad():
            for _ in range(n_iters):
                noise = torch.randn(n_samples, h_steps, self.action_dim, device=self.device)
                cand = (mean.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(lo, hi)
                z_cur = z0.unsqueeze(0).expand(n_samples, -1)
                for h_idx in range(h_steps):
                    a_h = cand[:, h_idx, :]
                    z_cur = z_cur + self.predictor(torch.cat([z_cur, a_h], dim=-1))
                scores = -((z_cur - z_goal_b) ** 2).mean(dim=-1)
                top_idx = torch.topk(scores, k_elites).indices
                elite = cand[top_idx]
                mean = elite.mean(dim=0)
                std = elite.std(dim=0, unbiased=False).clamp(min=1e-3)

        return [[float(v) for v in row] for row in mean.clamp(lo, hi).cpu().tolist()]

    def decode_obs(self, z: Any) -> Optional[List[float]]:
        """Optional hook distinct from ``decode`` so visualizers render latent heatmaps."""
        del z
        return None

    def save(self, path: str, *args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        if not self.ok or not path:
            return False
        import torch

        try:
            target_dir = os.path.dirname(os.path.abspath(path))
            os.makedirs(target_dir, exist_ok=True)
            tmp_path = f"{path}.tmp"
            payload = {
                "config": {
                    "obs_dim": self.obs_dim,
                    "action_dim": self.action_dim,
                    "latent_dim": self.latent_dim,
                    "hidden_dim": self.hidden_dim,
                    "sig_lambda": self.sig_lambda,
                    "sig_m": self.sig_m,
                    "sig_t": self.sig_t,
                    "lr": self.lr,
                    "batch_size": self.batch_size,
                    "buffer_size": self.buffer_size,
                    "cem_horizon": self.cem_horizon,
                    "cem_iters": self.cem_iters,
                    "cem_samples": self.cem_samples,
                    "cem_elites": self.cem_elites,
                    "action_low": self.action_low,
                    "action_high": self.action_high,
                    "seed": self.seed,
                },
                "encoder": {k: v.detach().cpu() for k, v in self.encoder.state_dict().items()},
                "predictor": {k: v.detach().cpu() for k, v in self.predictor.state_dict().items()},
                "sig_dirs": self._sig_dirs.detach().cpu(),
                "sig_t": self._sig_t.detach().cpu(),
                "step": int(self.step),
            }
            torch.save(payload, tmp_path)
            os.replace(tmp_path, path)
            return True
        except Exception:
            return False

    def load(self, path: str, *args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        if not self.ok or not path or not os.path.isfile(path):
            return False
        import torch

        try:
            payload = torch.load(path, map_location=self.device, weights_only=True)
            if not isinstance(payload, dict):
                return False
            cfg = payload.get("config") or {}
            if (
                int(cfg.get("obs_dim", self.obs_dim)) != self.obs_dim
                or int(cfg.get("action_dim", self.action_dim)) != self.action_dim
                or int(cfg.get("latent_dim", self.latent_dim)) != self.latent_dim
            ):
                return False
            self.encoder.load_state_dict(payload["encoder"])
            self.predictor.load_state_dict(payload["predictor"])
            if "sig_dirs" in payload:
                self._sig_dirs = payload["sig_dirs"].to(self.device)
            if "sig_t" in payload:
                self._sig_t = payload["sig_t"].to(self.device)
            self.step = int(payload.get("step", 0))
            return True
        except Exception:
            return False
