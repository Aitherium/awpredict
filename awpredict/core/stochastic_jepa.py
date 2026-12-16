"""Stochastic / multi-modal latent-variable JEPA (LV-JEPA) world model for ``awpredict``.

Conforms to ``awpredict.contracts.WorldModel`` (``ok``, ``observe``, ``encode``,
``predict``, ``surprise``, ``train_step``, ``plan``, ``save``, ``load``) and adds
multi-modal distribution prediction (``predict_distribution``) plus risk-sensitive
CVaR / minimax CEM planning.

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


class StochasticJEPAWorldModel:
    """Multi-modal Latent-Variable JEPA with Relaxed-WTA loss, SIGReg, and CVaR CEM.

    Pass ``deterministic=True`` or ``num_modes=1`` for an apples-to-apples matched
    deterministic MSE baseline sharing the same encoder/predictor capacity.
    """

    ok: bool = False

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        num_modes: int = 4,
        mode_dim: int = 16,
        deterministic: bool = False,
        wta_epsilon: float = 0.05,
        pi_weight: float = 0.25,
        reward_weight: float = 0.5,
        hazard_weight: float = 0.5,
        surprise_tau: float = 0.1,
        sig_lambda: float = 0.5,
        sig_m: int = 64,
        sig_t: int = 16,
        lr: float = 1e-3,
        batch_size: int = 64,
        buffer_size: int = 10000,
        cem_horizon: int = 1,
        cem_iters: int = 12,
        cem_samples: int = 128,
        cem_elites: int = 24,
        action_low: float = -1.0,
        action_high: float = 1.0,
        device: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        if deterministic or int(num_modes) <= 1:
            self.num_modes = 1
            self.deterministic = True
        else:
            self.num_modes = int(num_modes)
            self.deterministic = False
        self.mode_dim = int(mode_dim)
        self.wta_epsilon = float(wta_epsilon)
        self.pi_weight = float(pi_weight)
        self.reward_weight = float(reward_weight)
        self.hazard_weight = float(hazard_weight)
        self.surprise_tau = float(surprise_tau)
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
        self._buf: Deque[
            Tuple[List[float], List[float], List[float], float, float]
        ] = collections.deque(maxlen=self.buffer_size)
        self.step: int = 0
        self.ok: bool = False
        self.device: Any = None
        self.encoder: Any = None
        self.predictor: Any = None
        self.pi_head: Any = None
        self.risk_head: Any = None
        self.mode_codes: Any = None
        self._opt: Any = None
        self._sig_dirs: Any = None
        self._sig_t: Any = None
        self._plan_gen: Any = None

        self._ensure_torch_ready()

    def _init_mode_codes(self, torch: Any, nn: Any) -> Any:
        """Initialize well-separated antipodal/orthogonal mode latent codes u_k."""
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 137)
        if self.num_modes == 1:
            raw = torch.randn(1, self.mode_dim, generator=gen)
            raw = raw / raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            return nn.Parameter(raw.to(self.device))

        n_pairs = (self.num_modes + 1) // 2
        basis = torch.randn(max(n_pairs, self.mode_dim), self.mode_dim, generator=gen)
        q, _ = torch.linalg.qr(basis.T)
        dirs = q.T[:n_pairs]  # [n_pairs, mode_dim], orthonormal rows
        rows = []
        for idx in range(n_pairs):
            rows.append(dirs[idx] * 1.5)
            if len(rows) < self.num_modes:
                rows.append(-dirs[idx] * 1.5)
        codes = torch.stack(rows[: self.num_modes], dim=0).contiguous()
        return nn.Parameter(codes.to(self.device))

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

        pred_in = self.latent_dim + self.action_dim + self.mode_dim
        self.predictor = nn.Sequential(
            nn.Linear(pred_in, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
        ).to(self.device)

        self.pi_head = nn.Sequential(
            nn.Linear(self.latent_dim + self.action_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.num_modes),
        ).to(self.device)

        self.risk_head = nn.Sequential(
            nn.Linear(pred_in, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 2),
        ).to(self.device)

        self.mode_codes = self._init_mode_codes(torch, nn)

        params = self._all_parameters()
        self._opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-3)

        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        dirs = torch.randn(self.latent_dim, self.sig_m, generator=gen)
        dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-8)
        self._sig_dirs = dirs.to(self.device)
        self._sig_t = torch.linspace(0.2, 3.0, self.sig_t, device=self.device)
        self._plan_gen = torch.Generator(device="cpu").manual_seed(self.seed + 997)
        self.ok = True
        return True

    def _all_parameters(self) -> List[Any]:
        return (
            list(self.encoder.parameters())
            + list(self.predictor.parameters())
            + list(self.pi_head.parameters())
            + list(self.risk_head.parameters())
            + [self.mode_codes]
        )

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
        if isinstance(x, (int, float)) and expected_dim == 1 and math.isfinite(float(x)):
            return torch.tensor([[float(x)]], device=self.device, dtype=torch.float32), True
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

    def _forward_modes(self, z_t: Any, a_t: Any) -> Tuple[Any, Any, Any, Any]:
        """Compute per-mode predicted latents, mode logits, rewards, and hazard logits.

        Inputs:
            z_t: [B, D]
            a_t: [B, A]
        Returns:
            z_modes: [B, K, D]
            pi_logits: [B, K]
            rewards: [B, K]
            hazard_logits: [B, K]
        """
        import torch

        B = z_t.shape[0]
        K = self.num_modes
        z_exp = z_t.unsqueeze(1).expand(B, K, self.latent_dim)
        a_exp = a_t.unsqueeze(1).expand(B, K, self.action_dim)
        u_exp = self.mode_codes.unsqueeze(0).expand(B, K, self.mode_dim)
        inp = torch.cat([z_exp, a_exp, u_exp], dim=-1)

        delta = self.predictor(inp)
        z_modes = z_exp + delta

        pi_logits = self.pi_head(torch.cat([z_t, a_t], dim=-1))
        risk_out = self.risk_head(inp)
        rewards = risk_out[..., 0]
        hazard_logits = risk_out[..., 1]
        return z_modes, pi_logits, rewards, hazard_logits

    def observe(
        self,
        obs: Any,
        action: Any,
        next_obs: Any,
        reward: float = 0.0,
        hazard: float = 0.0,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        del args
        if not self.ok:
            return False
        o = self._to_vec(obs, self.obs_dim)
        a = self._to_vec(action, self.action_dim)
        no = self._to_vec(next_obs, self.obs_dim)
        if o is None or a is None or no is None:
            return False
        if "hazard_prob" in kwargs and hazard == 0.0:
            hazard = kwargs["hazard_prob"]
        try:
            r_val = float(reward)
            h_val = float(hazard)
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(r_val) and math.isfinite(h_val)):
            return False
        h_val = min(1.0, max(0.0, h_val))
        self._buf.append((o, a, no, r_val, h_val))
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

    def predict_distribution(
        self, z: Any, action: Any
    ) -> Optional[Tuple[Any, Any, Any, Any]]:
        """Predict full K-mode latent distribution, probabilities, rewards, and hazards.

        Returns ``(z_modes [B, K, D], probs [B, K], rewards [B, K], hazards [B, K])``
        or ``None`` when degraded / invalid inputs.
        """
        if not self.ok or z is None:
            return None
        import torch
        import torch.nn.functional as F

        z_t, _ = self._to_batch_tensor(z, self.latent_dim)
        a_t, _ = self._to_batch_tensor(action, self.action_dim)
        if z_t is None or a_t is None:
            return None
        if a_t.shape[0] == 1 and z_t.shape[0] > 1:
            a_t = a_t.expand(z_t.shape[0], -1)
        elif z_t.shape[0] != a_t.shape[0]:
            return None

        p_train = self.predictor.training
        pi_train = self.pi_head.training
        r_train = self.risk_head.training
        self.predictor.eval()
        self.pi_head.eval()
        self.risk_head.eval()
        with torch.no_grad():
            z_modes, pi_logits, rewards, hazard_logits = self._forward_modes(z_t, a_t)
            probs = (
                torch.ones(z_t.shape[0], 1, device=self.device, dtype=torch.float32)
                if self.num_modes == 1
                else F.softmax(pi_logits, dim=-1)
            )
            hazards = torch.sigmoid(hazard_logits)
        if p_train:
            self.predictor.train()
        if pi_train:
            self.pi_head.train()
        if r_train:
            self.risk_head.train()
        return z_modes, probs, rewards, hazards

    def predict(self, z: Any, action: Any, **kwargs: Any) -> Any:
        """Contract-compatible next-latent prediction (top mode by default, or mean)."""
        if not self.ok or z is None:
            return None

        z_t, z_sq = self._to_batch_tensor(z, self.latent_dim)
        a_t, a_sq = self._to_batch_tensor(action, self.action_dim)
        if z_t is None or a_t is None:
            return None
        dist = self.predict_distribution(z_t, a_t)
        if dist is None:
            return None
        z_modes, probs, _, _ = dist
        mode = str(kwargs.get("mode", "top")).lower()
        if mode == "mean":
            z_hat = (probs.unsqueeze(-1) * z_modes).sum(dim=1)
        else:
            top_k = probs.argmax(dim=-1)
            idx = top_k.view(-1, 1, 1).expand(-1, 1, self.latent_dim)
            z_hat = z_modes.gather(1, idx).squeeze(1)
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
        gcf_sq = torch.exp(-(self._sig_t**2)).view(1, -1)
        return ((ecf_sq - gcf_sq) ** 2).mean()

    def surprise(
        self,
        obs: Any,
        action: Any,
        next_obs: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Optional[float]:
        """Probability-weighted mixture free-energy surprise in latent space.

        Reduces identically to MSE when ``num_modes == 1``. For multi-modal
        models, valid stochastic outcomes matching a high-probability mode have
        low surprise while out-of-distribution transitions (including illegal
        midpoints) spike high.
        """
        del args
        if not self.ok:
            return None
        import torch
        import torch.nn.functional as F

        o_t, _ = self._to_batch_tensor(obs, self.obs_dim)
        a_t, _ = self._to_batch_tensor(action, self.action_dim)
        no_t, _ = self._to_batch_tensor(next_obs, self.obs_dim)
        if o_t is None or a_t is None or no_t is None:
            return None
        if o_t.shape[0] != no_t.shape[0]:
            return None
        if a_t.shape[0] == 1 and o_t.shape[0] > 1:
            a_t = a_t.expand(o_t.shape[0], -1)
        elif a_t.shape[0] != o_t.shape[0]:
            return None

        tau = max(1e-4, float(kwargs.get("tau", self.surprise_tau)))

        enc_tr = self.encoder.training
        pred_tr = self.predictor.training
        pi_tr = self.pi_head.training
        self.encoder.eval()
        self.predictor.eval()
        self.pi_head.eval()
        with torch.no_grad():
            z0 = self.encoder(o_t)
            z1 = self.encoder(no_t)
            z_modes, pi_logits, _, _ = self._forward_modes(z0, a_t)
            per_mode_mse = ((z_modes - z1.unsqueeze(1)) ** 2).mean(dim=-1)  # [B, K]
            if self.num_modes == 1:
                energy = per_mode_mse.squeeze(1)
            else:
                log_probs = F.log_softmax(pi_logits, dim=-1).clamp(min=-20.0)
                energy = -tau * torch.logsumexp(
                    log_probs - per_mode_mse / tau, dim=-1
                )
            val = float(energy.clamp(min=0.0).mean().item())
        if enc_tr:
            self.encoder.train()
        if pred_tr:
            self.predictor.train()
        if pi_tr:
            self.pi_head.train()
        return val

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
        import torch.nn.functional as F

        bs = min(int(batch_size or self.batch_size), len(self._buf))
        if bs < 2:
            return None

        self.encoder.train()
        self.predictor.train()
        self.pi_head.train()
        self.risk_head.train()
        buf_list = list(self._buf)
        n_buf = len(buf_list)
        all_obs = torch.tensor(
            [b[0] for b in buf_list], device=self.device, dtype=torch.float32
        )
        all_act = torch.tensor(
            [b[1] for b in buf_list], device=self.device, dtype=torch.float32
        )
        all_nxt = torch.tensor(
            [b[2] for b in buf_list], device=self.device, dtype=torch.float32
        )
        all_rew = torch.tensor(
            [b[3] for b in buf_list], device=self.device, dtype=torch.float32
        )
        all_haz = torch.tensor(
            [b[4] for b in buf_list], device=self.device, dtype=torch.float32
        )
        last_metrics: Dict[str, Any] = {}

        for _ in range(max(1, int(steps))):
            if bs < n_buf:
                idx = torch.tensor(
                    self._rng.sample(range(n_buf), bs),
                    device=self.device,
                    dtype=torch.long,
                )
                obs_b = all_obs.index_select(0, idx)
                act_b = all_act.index_select(0, idx)
                nxt_b = all_nxt.index_select(0, idx)
                rew_b = all_rew.index_select(0, idx)
                haz_b = all_haz.index_select(0, idx)
            else:
                obs_b, act_b, nxt_b, rew_b, haz_b = (
                    all_obs,
                    all_act,
                    all_nxt,
                    all_rew,
                    all_haz,
                )

            z0 = self.encoder(obs_b)
            z1 = self.encoder(nxt_b)
            z_modes, pi_logits, pred_rewards, pred_hazard_logits = self._forward_modes(
                z0, act_b
            )

            # Stop-gradient on prediction target z1 (standard JEPA) prevents the
            # encoder from collapsing distinct stochastic outcomes onto one point,
            # while SIGReg on live [z0, z1] keeps representations isotropic.
            per_mode_mse = ((z_modes - z1.detach().unsqueeze(1)) ** 2).mean(dim=-1)  # [B, K]
            k_star = per_mode_mse.detach().argmin(dim=-1)  # [B]
            bok_mse = per_mode_mse.gather(1, k_star.unsqueeze(1)).squeeze(1).mean()

            if self.num_modes == 1:
                pred_loss = per_mode_mse.mean()
                pi_loss = z0.new_zeros(())
            else:
                eps = min(0.5, max(0.0, self.wta_epsilon))
                weights = torch.full_like(per_mode_mse, eps / (self.num_modes - 1))
                weights.scatter_(1, k_star.unsqueeze(1), 1.0 - eps)
                pred_loss = (weights * per_mode_mse).sum(dim=-1).mean()
                pi_loss = F.cross_entropy(pi_logits, k_star)

            win_rew = pred_rewards.gather(1, k_star.unsqueeze(1)).squeeze(1)
            win_haz_logit = pred_hazard_logits.gather(1, k_star.unsqueeze(1)).squeeze(1)
            rew_loss = F.mse_loss(win_rew, rew_b)
            haz_loss = F.binary_cross_entropy_with_logits(win_haz_logit, haz_b)

            sig = self._sigreg(torch.cat([z0, z1], dim=0))
            loss = (
                pred_loss
                + self.sig_lambda * sig
                + self.pi_weight * pi_loss
                + self.reward_weight * rew_loss
                + self.hazard_weight * haz_loss
            )

            self._opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._all_parameters(), 1.0)
            self._opt.step()
            self.step += 1

            last_metrics = {
                "loss": float(loss.item()),
                "mse": float(bok_mse.item()),
                "best_of_k_mse": float(bok_mse.item()),
                "pred_loss": float(pred_loss.item()),
                "pi_loss": float(pi_loss.item()),
                "reward_loss": float(rew_loss.item()),
                "hazard_loss": float(haz_loss.item()),
                "sigreg": float(sig.item()),
                "step": self.step,
            }

        return last_metrics

    def _rollout_branches(
        self,
        z0: Any,
        cand: Any,
        rollout_samples: int,
    ) -> Tuple[Any, Any, Any, Any]:
        """Roll out candidate action sequences [N, H, A] through the stochastic dynamics.

        Uses exact K-branching expansion when ``K ** H <= 64`` and Monte Carlo
        trajectory sampling otherwise.

        Returns ``(z_final [N, M, D], probs [N, M], cum_reward [N, M], cum_hazard [N, M])``.
        """
        import torch
        import torch.nn.functional as F

        N, H, _ = cand.shape
        K = self.num_modes

        if K**H <= 64:
            z_cur = z0.unsqueeze(0).unsqueeze(1).expand(N, 1, self.latent_dim)
            probs_cur = torch.ones(N, 1, device=self.device, dtype=torch.float32)
            cum_r = torch.zeros(N, 1, device=self.device, dtype=torch.float32)
            surv = torch.ones(N, 1, device=self.device, dtype=torch.float32)

            for h_idx in range(H):
                B_cur = z_cur.shape[1]
                a_h = cand[:, h_idx, :].unsqueeze(1).expand(N, B_cur, self.action_dim)
                z_flat = z_cur.reshape(N * B_cur, self.latent_dim)
                a_flat = a_h.reshape(N * B_cur, self.action_dim)
                z_next, pi_logits, rews, haz_logits = self._forward_modes(z_flat, a_flat)
                step_p = (
                    torch.ones(N * B_cur, 1, device=self.device, dtype=torch.float32)
                    if K == 1
                    else F.softmax(pi_logits, dim=-1)
                )
                step_h = torch.sigmoid(haz_logits)

                B_next = B_cur * K
                z_cur = z_next.reshape(N, B_next, self.latent_dim)
                probs_cur = (
                    probs_cur.unsqueeze(-1) * step_p.reshape(N, B_cur, K)
                ).reshape(N, B_next)
                cum_r = (cum_r.unsqueeze(-1) + rews.reshape(N, B_cur, K)).reshape(
                    N, B_next
                )
                surv = (
                    surv.unsqueeze(-1) * (1.0 - step_h.reshape(N, B_cur, K))
                ).reshape(N, B_next)

            probs_cur = probs_cur / probs_cur.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            return z_cur, probs_cur, cum_r, (1.0 - surv).clamp(0.0, 1.0)

        M = max(16, int(rollout_samples))
        z_cur = z0.unsqueeze(0).unsqueeze(1).expand(N, M, self.latent_dim).clone()
        probs_cur = torch.full((N, M), 1.0 / M, device=self.device, dtype=torch.float32)
        cum_r = torch.zeros(N, M, device=self.device, dtype=torch.float32)
        surv = torch.ones(N, M, device=self.device, dtype=torch.float32)

        for h_idx in range(H):
            a_h = cand[:, h_idx, :].unsqueeze(1).expand(N, M, self.action_dim)
            z_flat = z_cur.reshape(N * M, self.latent_dim)
            a_flat = a_h.reshape(N * M, self.action_dim)
            z_next, pi_logits, rews, haz_logits = self._forward_modes(z_flat, a_flat)
            step_p = F.softmax(pi_logits, dim=-1)
            step_h = torch.sigmoid(haz_logits)

            k_idx = torch.multinomial(
                step_p.cpu(), 1, generator=self._plan_gen
            ).to(self.device)  # [N*M, 1]
            z_sel = z_next.gather(
                1, k_idx.unsqueeze(-1).expand(-1, 1, self.latent_dim)
            ).squeeze(1)
            r_sel = rews.gather(1, k_idx).squeeze(1)
            h_sel = step_h.gather(1, k_idx).squeeze(1)

            z_cur = z_sel.reshape(N, M, self.latent_dim)
            cum_r = cum_r + r_sel.reshape(N, M)
            surv = surv * (1.0 - h_sel.reshape(N, M))

        return z_cur, probs_cur, cum_r, (1.0 - surv).clamp(0.0, 1.0)

    @staticmethod
    def _aggregate_risk(
        util: Any,
        probs: Any,
        risk_mode: str,
        cvar_alpha: float,
    ) -> Any:
        """Aggregate branch utilities ``[N, M]`` with probabilities ``[N, M]``."""
        import torch

        mode = str(risk_mode).lower()
        if mode == "mean":
            return (probs * util).sum(dim=-1)
        if mode == "minimax":
            mask = probs >= 0.05
            has_any = mask.any(dim=-1, keepdim=True)
            top_mask = probs == probs.max(dim=-1, keepdim=True).values
            active = torch.where(has_any, mask, top_mask)
            masked_u = torch.where(active, util, torch.full_like(util, float("inf")))
            return masked_u.min(dim=-1).values

        # Exact weighted discrete CVaR at lower tail alpha in (0, 1]
        alpha = max(1e-4, min(1.0, float(cvar_alpha)))
        sorted_u, idx = torch.sort(util, dim=-1)
        sorted_p = probs.gather(1, idx)
        cum_p = torch.cumsum(sorted_p, dim=-1)
        prev_cum = cum_p - sorted_p
        take = (cum_p.clamp(max=alpha) - prev_cum.clamp(max=alpha)).clamp(min=0.0)
        denom = take.sum(dim=-1).clamp(min=1e-8)
        return (take * sorted_u).sum(dim=-1) / denom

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
        risk_mode: str = "cvar",
        cvar_alpha: float = 0.25,
        goal_weight: float = 1.0,
        reward_weight: float = 0.02,
        hazard_penalty: float = 0.1,
        rollout_samples: int = 32,
        **kwargs: Any,
    ) -> List[List[float]]:
        """Risk-sensitive CEM planner supporting ``mean``, ``cvar``, and ``minimax``."""
        if goal is None and "goal_obs" in kwargs:
            goal = kwargs["goal_obs"]
        if not self.ok:
            return []
        if goal is None and reward_weight == 0.0 and hazard_penalty == 0.0:
            return []
        import torch

        z0 = self.encode(obs)
        if z0 is None:
            return []
        zg = None
        if goal is not None:
            zg = self.encode(goal)
            if zg is None:
                return []

        H = max(1, int(horizon or self.cem_horizon))
        n_iters = max(1, int(iters or self.cem_iters))
        N = max(8, int(samples or self.cem_samples))
        E = max(2, min(N, int(elites or self.cem_elites)))
        lo = self.action_low if action_low is None else float(action_low)
        hi = self.action_high if action_high is None else float(action_high)

        mean = torch.zeros(H, self.action_dim, device=self.device, dtype=torch.float32)
        std = torch.full(
            (H, self.action_dim),
            max(1e-3, (hi - lo) * 0.5),
            device=self.device,
            dtype=torch.float32,
        )

        p_train = self.predictor.training
        pi_train = self.pi_head.training
        r_train = self.risk_head.training
        self.predictor.eval()
        self.pi_head.eval()
        self.risk_head.eval()

        with torch.no_grad():
            for _ in range(n_iters):
                noise = torch.randn(
                    N, H, self.action_dim, generator=self._plan_gen
                ).to(self.device)
                cand = (mean.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(lo, hi)
                z_fin, probs, cum_r, cum_h = self._rollout_branches(
                    z0, cand, rollout_samples
                )
                util = float(reward_weight) * cum_r - float(hazard_penalty) * cum_h
                if zg is not None and goal_weight != 0.0:
                    goal_mse = ((z_fin - zg.view(1, 1, -1)) ** 2).mean(dim=-1)
                    util = util - float(goal_weight) * goal_mse
                scores = self._aggregate_risk(util, probs, risk_mode, cvar_alpha)
                top_idx = torch.topk(scores, E).indices
                elite = cand[top_idx]
                mean = elite.mean(dim=0)
                std = elite.std(dim=0, unbiased=False).clamp(min=1e-3)

        if p_train:
            self.predictor.train()
        if pi_train:
            self.pi_head.train()
        if r_train:
            self.risk_head.train()

        return [[float(v) for v in row] for row in mean.clamp(lo, hi).cpu().tolist()]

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
                    "num_modes": self.num_modes,
                    "mode_dim": self.mode_dim,
                    "deterministic": self.deterministic,
                    "wta_epsilon": self.wta_epsilon,
                    "pi_weight": self.pi_weight,
                    "reward_weight": self.reward_weight,
                    "hazard_weight": self.hazard_weight,
                    "surprise_tau": self.surprise_tau,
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
                "encoder": {
                    k: v.detach().cpu() for k, v in self.encoder.state_dict().items()
                },
                "predictor": {
                    k: v.detach().cpu() for k, v in self.predictor.state_dict().items()
                },
                "pi_head": {
                    k: v.detach().cpu() for k, v in self.pi_head.state_dict().items()
                },
                "risk_head": {
                    k: v.detach().cpu() for k, v in self.risk_head.state_dict().items()
                },
                "mode_codes": self.mode_codes.detach().cpu(),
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
                or int(cfg.get("num_modes", self.num_modes)) != self.num_modes
                or int(cfg.get("mode_dim", self.mode_dim)) != self.mode_dim
            ):
                return False
            self.encoder.load_state_dict(payload["encoder"])
            self.predictor.load_state_dict(payload["predictor"])
            self.pi_head.load_state_dict(payload["pi_head"])
            self.risk_head.load_state_dict(payload["risk_head"])
            with torch.no_grad():
                self.mode_codes.copy_(payload["mode_codes"].to(self.device))
            if "sig_dirs" in payload:
                self._sig_dirs = payload["sig_dirs"].to(self.device)
            if "sig_t" in payload:
                self._sig_t = payload["sig_t"].to(self.device)
            self.step = int(payload.get("step", 0))
            return True
        except Exception:
            return False
