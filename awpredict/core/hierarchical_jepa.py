"""Hierarchical Long-Horizon JEPA (H-JEPA) world model for ``awpredict``.

Two-timescale latent dynamics engine conforming to ``awpredict.contracts.WorldModel``:

  * **Shared Encoder** ``E(obs) -> z in R^D`` with non-affine ``LayerNorm`` and
    Epps-Pulley SIGReg anti-collapse regularization (no EMA, no stop-gradient).
  * **Level-0 Fast Predictor** ``P0(z_t, a_t) -> LayerNorm(z_t + delta_0)`` at
    primitive step stride ``dt = 1`` (supports discrete one-hot and continuous actions),
    trained with 1-step and short multi-step rollout consistency.
  * **Level-1 Macro Predictor** ``P1(z_t, g_c) -> LayerNorm(z_t + delta_1)`` over
    temporal stride ``macro_stride = k`` with a **SimVQ Macro-Option Codebook**
    (fixed raw anchors + shared projection MLP, codebook-only VQ loss) and a
    learned **Option Affordance Prior** ``Pi_1(c | z_t)`` that prevents macro
    rollouts from hallucinating infeasible transitions (e.g., walking through
    walls or locked doors).
  * **Goal-Conditioned Level-0 Policy Head** ``pi_0(z_t, z_goal - z_t)`` trained
    via hindsight relabeling over ``1..k`` step windows to warm-start Level-0 MPC.
  * **2-Level Hierarchical Planner**: Level-1 deduplicated latent frontier search
    over ``macro_horizon`` macro-steps (spanning 100-250+ primitive steps) chooses
    the first macro waypoint ``z_subgoal = P1(z_0, g_0*)``, and Level-0 CEM/MPC
    (``H = macro_stride``) synthesizes primitive actions to reach ``z_subgoal``
    (or directly reaches ``z_goal`` when within 1 macro stride).

All ``torch`` imports are deferred until instantiation or method execution so
importing this module leaves ``sys.modules`` clean.
"""

from __future__ import annotations

import collections
import importlib.util
import math
import os
import random
from typing import Any, Deque, Dict, List, Optional, Tuple


class HierarchicalJEPAWorldModel:
    """2-level Hierarchical JEPA world model with SimVQ macro-options and SIGReg."""

    ok: bool = False

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        macro_stride: int = 8,
        num_options: int = 32,
        discrete_actions: bool = True,
        sig_lambda: float = 0.25,
        sig_m: int = 32,
        sig_t: int = 11,
        l0_weight: float = 3.0,
        iso_weight: float = 1.5,
        macro_weight: float = 2.0,
        vq_weight: float = 2.0,
        prior_weight: float = 0.5,
        policy_weight: float = 0.8,
        l0_rollout_steps: int = 3,
        lr: float = 2.0e-3,
        batch_size: int = 128,
        buffer_size: int = 28000,
        flat_horizon: int = 12,
        macro_horizon: int = 22,
        macro_beam_width: int = 48,
        macro_branch_k: int = 5,
        min_option_prob: float = 0.05,
        dedup_rms: float = 0.28,
        goal_rms_tol: float = 0.22,
        direct_goal_rms: float = 0.25,
        cem_iters: int = 3,
        cem_samples: int = 96,
        cem_elites: int = 16,
        kl_beta: float = 0.06,
        action_low: float = -1.0,
        action_high: float = 1.0,
        device: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.macro_stride = max(2, int(macro_stride))
        self.num_options = max(2, int(num_options))
        self.discrete_actions = bool(discrete_actions)
        self.sig_lambda = float(sig_lambda)
        self.sig_m = int(sig_m)
        self.sig_t = int(sig_t)
        self.l0_weight = float(l0_weight)
        self.iso_weight = float(iso_weight)
        self.macro_weight = float(macro_weight)
        self.vq_weight = float(vq_weight)
        self.prior_weight = float(prior_weight)
        self.policy_weight = float(policy_weight)
        self.l0_rollout_steps = max(2, int(l0_rollout_steps))
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.buffer_size = int(buffer_size)
        self.flat_horizon = max(1, int(flat_horizon))
        self.macro_horizon = max(1, int(macro_horizon))
        self.macro_beam_width = max(4, int(macro_beam_width))
        self.macro_branch_k = max(2, int(macro_branch_k))
        self.min_option_prob = float(min_option_prob)
        self.dedup_rms = float(dedup_rms)
        self.goal_rms_tol = float(goal_rms_tol)
        self.direct_goal_rms = float(direct_goal_rms)
        self.cem_iters = max(1, int(cem_iters))
        self.cem_samples = max(16, int(cem_samples))
        self.cem_elites = max(2, min(self.cem_samples, int(cem_elites)))
        self.kl_beta = float(kl_beta)
        self.action_low = float(action_low)
        self.action_high = float(action_high)
        self.seed = int(seed)
        self._requested_device = device

        self._rng = random.Random(self.seed)
        self._cur_ep: List[Tuple[List[float], List[float], List[float]]] = []
        self._buf_1step: Deque[Tuple[List[float], List[float], List[float]]] = (
            collections.deque(maxlen=self.buffer_size)
        )
        self._buf_l0_win: Deque[Tuple[List[List[float]], List[List[float]]]] = (
            collections.deque(maxlen=self.buffer_size)
        )
        self._buf_macro: Deque[Tuple[List[float], List[float]]] = collections.deque(
            maxlen=self.buffer_size
        )
        self._buf_macro2: Deque[Tuple[List[float], List[float], List[float]]] = (
            collections.deque(maxlen=self.buffer_size)
        )
        self._buf_subgoal: Deque[Tuple[List[float], List[float], List[float]]] = (
            collections.deque(maxlen=self.buffer_size * 2)
        )

        self.step: int = 0
        self.ok: bool = False
        self.device: Any = None
        self.encoder: Any = None
        self.predictor0: Any = None
        self.macro_predictor: Any = None
        self.code_proj: Any = None
        self._raw_codes: Any = None
        self.option_prior: Any = None
        self.policy0: Any = None
        self._opt: Any = None
        self._sig_dirs: Any = None
        self._sig_t: Any = None
        self.last_plan_info: Dict[str, Any] = {}
        self._plan_history: Deque[Tuple[Any, int]] = collections.deque(maxlen=32)
        self._plan_goal_z: Any = None
        self._plan_mode_tag: Optional[str] = None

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
            self.device = torch.device("cpu")

        D = self.latent_dim
        H = self.hidden_dim

        # Shared encoder E(obs) -> z in R^D with non-affine LayerNorm so MSE
        # cannot collapse latent scale while SIGReg keeps directions isotropic.
        self.encoder = nn.Sequential(
            nn.Linear(self.obs_dim, H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.GELU(),
            nn.Linear(H, D),
            nn.LayerNorm(D, elementwise_affine=False),
        ).to(self.device)

        # Level-0 fast gated-residual predictor P0(z_t, a_t) -> gate * delta_0
        # Multiplicative sigmoid gate allows exact fixed points (delta = 0) on
        # blocked/collision boundaries while preserving smooth open-space motion.
        class _GatedResidualNet(nn.Module):
            def __init__(self, in_dim: int, hid: int, out_dim: int) -> None:
                super().__init__()
                self.trunk = nn.Sequential(
                    nn.Linear(in_dim, hid),
                    nn.GELU(),
                    nn.Linear(hid, hid),
                    nn.GELU(),
                )
                self.delta = nn.Linear(hid, out_dim)
                self.gate = nn.Linear(hid, out_dim)

            def forward(self, x: Any) -> Any:
                h = self.trunk(x)
                return torch.sigmoid(self.gate(h)) * self.delta(h)

        self.predictor0 = _GatedResidualNet(D + self.action_dim, H, D).to(self.device)

        # SimVQ Macro-Option Codebook: fixed normalized anchors projected via
        # shared MLP so every gradient step updates the entire codebook geometry.
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 17)
        raw = torch.randn(self.num_options, D, generator=gen)
        raw = raw / raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        self._raw_codes = raw.to(self.device)
        self.code_proj = nn.Sequential(
            nn.Linear(D, H),
            nn.GELU(),
            nn.Linear(H, D),
        ).to(self.device)

        # Level-1 macro residual predictor P1(z_t, g_c) -> delta_1
        self.macro_predictor = nn.Sequential(
            nn.Linear(D + D, H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.GELU(),
            nn.Linear(H, D),
        ).to(self.device)

        # Option affordance prior Pi_1(c | z_t) -> logits [num_options]
        self.option_prior = nn.Sequential(
            nn.Linear(D, H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.GELU(),
            nn.Linear(H, self.num_options),
        ).to(self.device)

        # Goal-conditioned Level-0 policy/inverse head pi_0(z_t, z_goal - z_t)
        self.policy0 = nn.Sequential(
            nn.Linear(D + D, H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.GELU(),
            nn.Linear(H, self.action_dim),
        ).to(self.device)

        self._opt = torch.optim.AdamW(self._all_params(), lr=self.lr, weight_decay=1e-4)

        sig_gen = torch.Generator(device="cpu").manual_seed(self.seed)
        dirs = torch.randn(D, self.sig_m, generator=sig_gen)
        dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-8)
        self._sig_dirs = dirs.to(self.device)
        self._sig_t = torch.linspace(0.2, 3.0, self.sig_t, device=self.device)
        self.ok = True
        return True

    def _all_params(self) -> List[Any]:
        params: List[Any] = []
        for mod in (
            self.encoder,
            self.predictor0,
            self.code_proj,
            self.macro_predictor,
            self.option_prior,
            self.policy0,
        ):
            params.extend(mod.parameters())
        return params

    def _set_train(self, training: bool) -> None:
        for mod in (
            self.encoder,
            self.predictor0,
            self.code_proj,
            self.macro_predictor,
            self.option_prior,
            self.policy0,
        ):
            mod.train(training)

    # -- Conversion helpers --------------------------------------------------
    def _to_vec(self, x: Any, expected_dim: int) -> Optional[List[float]]:
        if x is None:
            return None
        if hasattr(x, "detach") and callable(x.detach):
            x = x.detach().cpu().tolist()
        elif hasattr(x, "tolist") and callable(x.tolist):
            x = x.tolist()
        if isinstance(x, bool):
            return None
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

    def _to_action_vec(self, action: Any) -> Optional[List[float]]:
        if action is None or isinstance(action, bool):
            return None
        if self.discrete_actions:
            if isinstance(action, int):
                if 0 <= action < self.action_dim:
                    vec = [0.0] * self.action_dim
                    vec[action] = 1.0
                    return vec
                return None
            if hasattr(action, "ndim") and getattr(action, "ndim", 1) == 0:
                idx = int(action.item())
                if 0 <= idx < self.action_dim:
                    vec = [0.0] * self.action_dim
                    vec[idx] = 1.0
                    return vec
                return None
        return self._to_vec(action, self.action_dim)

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

    def _to_action_batch_tensor(self, action: Any) -> Tuple[Any, bool]:
        import torch

        if self.discrete_actions:
            if isinstance(action, int) and not isinstance(action, bool):
                vec = self._to_action_vec(action)
                if vec is None:
                    return None, False
                return torch.tensor([vec], device=self.device, dtype=torch.float32), True
            if torch.is_tensor(action) and action.dtype in (
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.uint8,
            ):
                if action.ndim == 0:
                    idx = int(action.item())
                    if 0 <= idx < self.action_dim:
                        oh = torch.zeros(1, self.action_dim, device=self.device)
                        oh[0, idx] = 1.0
                        return oh, True
                    return None, False
                if action.ndim == 1 and int(action.min()) >= 0 and int(action.max()) < self.action_dim:
                    import torch.nn.functional as F

                    oh = F.one_hot(action.to(self.device, dtype=torch.long), self.action_dim).float()
                    return oh, False
                return None, False
            if isinstance(action, (list, tuple)) and action and all(
                isinstance(v, int) and not isinstance(v, bool) for v in action
            ):
                # Ambiguous when len == action_dim with 0/1 entries -> treat as vector if binary
                if len(action) == self.action_dim and all(v in (0, 1) for v in action) and sum(action) == 1:
                    return (
                        torch.tensor([[float(v) for v in action]], device=self.device, dtype=torch.float32),
                        True,
                    )
                if all(0 <= v < self.action_dim for v in action):
                    import torch.nn.functional as F

                    idx_t = torch.tensor(action, device=self.device, dtype=torch.long)
                    return F.one_hot(idx_t, self.action_dim).float(), False
        return self._to_batch_tensor(action, self.action_dim)

    @staticmethod
    def _vecs_close(a: List[float], b: List[float], tol: float = 1e-4) -> bool:
        if len(a) != len(b):
            return False
        return all(abs(x - y) <= tol for x, y in zip(a, b))

    # -- Core tensor forward ops ---------------------------------------------
    def _codebook(self) -> Any:
        return self.code_proj(self._raw_codes)

    def _predict_step_tensor(self, z: Any, a: Any) -> Any:
        import torch
        import torch.nn.functional as F

        dz = self.predictor0(torch.cat([z, a], dim=-1))
        return F.layer_norm(z + dz, (self.latent_dim,))

    def _predict_macro_tensor(self, z: Any, g: Any) -> Any:
        import torch
        import torch.nn.functional as F

        dz = self.macro_predictor(torch.cat([z, g], dim=-1))
        return F.layer_norm(z + dz, (self.latent_dim,))

    def _sigreg(self, z: Any) -> Any:
        """Epps-Pulley SIGReg over raw latents z [B, D] against N(0, I)."""
        import torch

        if z.shape[0] < 4:
            return z.new_zeros(())
        proj = z @ self._sig_dirs  # [B, M]
        arg = self._sig_t[:, None, None] * proj[None, :, :]  # [T, B, M]
        re = arg.cos().mean(dim=1) - torch.exp(-(self._sig_t ** 2) / 2.0)[:, None]
        im = arg.sin().mean(dim=1)
        return (re ** 2 + im ** 2).mean()

    # -- WorldModel protocol -------------------------------------------------
    def observe(
        self,
        obs: Any,
        action: Any,
        next_obs: Any,
        done: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        """Record a transition in the trajectory buffer for Level-0 and Level-1 training."""
        del args, kwargs
        if not self.ok:
            return False
        o = self._to_vec(obs, self.obs_dim)
        a = self._to_action_vec(action)
        no = self._to_vec(next_obs, self.obs_dim)
        if o is None or a is None or no is None:
            return False

        # Start a fresh episode if the incoming obs breaks trajectory continuity
        if self._cur_ep and not self._vecs_close(self._cur_ep[-1][2], o):
            self._cur_ep = []

        self._cur_ep.append((o, a, no))
        self._buf_1step.append((o, a, no))
        self._buf_subgoal.append((o, no, a))

        ep_len = len(self._cur_ep)

        # Short Level-0 rollout window
        if ep_len >= self.l0_rollout_steps:
            win = self._cur_ep[-self.l0_rollout_steps :]
            win_obs = [t[0] for t in win] + [win[-1][2]]
            win_act = [t[1] for t in win]
            self._buf_l0_win.append((win_obs, win_act))

        # Hindsight subgoal tuples across intermediate horizons 1..macro_stride
        for h_step in (2, 3, max(2, self.macro_stride // 2), max(2, self.macro_stride - 2)):
            if ep_len >= h_step and h_step < self.macro_stride:
                t_h = self._cur_ep[-h_step]
                self._buf_subgoal.append((t_h[0], no, t_h[1]))

        # True k-step macro transition (z_t, z_{t+k})
        if ep_len >= self.macro_stride:
            t_k = self._cur_ep[-self.macro_stride]
            self._buf_macro.append((t_k[0], no))
            self._buf_subgoal.append((t_k[0], no, t_k[1]))

        # True 2k-step macro pair (z_t, z_{t+k}, z_{t+2k}) for 2-step rollout consistency
        if ep_len >= 2 * self.macro_stride:
            o0 = self._cur_ep[-2 * self.macro_stride][0]
            o1 = self._cur_ep[-self.macro_stride][0]
            self._buf_macro2.append((o0, o1, no))

        if done:
            self._cur_ep = []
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
        """Level-0 step predictor: P0(z_t, a_t) -> predicted z_{t+1}."""
        del kwargs
        if not self.ok or z is None:
            return None
        import torch

        z_t, z_sq = self._to_batch_tensor(z, self.latent_dim)
        a_t, a_sq = self._to_action_batch_tensor(action)
        if z_t is None or a_t is None:
            return None
        if a_t.shape[0] == 1 and z_t.shape[0] > 1:
            a_t = a_t.expand(z_t.shape[0], -1)
        elif z_t.shape[0] != a_t.shape[0]:
            return None
        was_training = self.predictor0.training
        self.predictor0.eval()
        with torch.no_grad():
            z_hat = self._predict_step_tensor(z_t, a_t)
        if was_training:
            self.predictor0.train()
        return z_hat.squeeze(0) if (z_sq and a_sq) else z_hat

    def quantize_macro(self, z_t: Any, z_next_k: Any) -> Optional[Tuple[Any, Any]]:
        """Quantize true k-step displacement ``z_{t+k} - z_t`` onto the SimVQ codebook."""
        if not self.ok or z_t is None or z_next_k is None:
            return None
        import torch

        zt, sq0 = self._to_batch_tensor(z_t, self.latent_dim)
        zk, sq1 = self._to_batch_tensor(z_next_k, self.latent_dim)
        if zt is None or zk is None or zt.shape[0] != zk.shape[0]:
            return None
        was_training = self.code_proj.training
        self.code_proj.eval()
        with torch.no_grad():
            codes = self._codebook()
            dz = zk - zt
            idx = torch.cdist(dz, codes).argmin(dim=-1)
            q = codes[idx]
        if was_training:
            self.code_proj.train()
        if sq0 and sq1:
            return int(idx[0].item()), q.squeeze(0)
        return idx, q

    def predict_macro(self, z: Any, option: Any) -> Any:
        """Level-1 macro predictor: P1(z_t, g_c) -> predicted z_{t+k}."""
        if not self.ok or z is None or option is None:
            return None
        import torch

        z_t, z_sq = self._to_batch_tensor(z, self.latent_dim)
        if z_t is None:
            return None

        was_proj = self.code_proj.training
        was_p1 = self.macro_predictor.training
        self.code_proj.eval()
        self.macro_predictor.eval()
        with torch.no_grad():
            codes = self._codebook()
            g_sq = False
            if isinstance(option, int) and not isinstance(option, bool):
                if not (0 <= option < self.num_options):
                    return None
                g_t = codes[option].unsqueeze(0)
                g_sq = True
            elif torch.is_tensor(option) and option.dtype in (
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.uint8,
            ):
                if option.ndim == 0:
                    idx = int(option.item())
                    if not (0 <= idx < self.num_options):
                        return None
                    g_t = codes[idx].unsqueeze(0)
                    g_sq = True
                elif option.ndim == 1:
                    if int(option.min()) < 0 or int(option.max()) >= self.num_options:
                        return None
                    g_t = codes[option.to(self.device, dtype=torch.long)]
                else:
                    return None
            else:
                g_t, g_sq = self._to_batch_tensor(option, self.latent_dim)
                if g_t is None:
                    return None

            if g_t.shape[0] == 1 and z_t.shape[0] > 1:
                g_t = g_t.expand(z_t.shape[0], -1)
            elif z_t.shape[0] != g_t.shape[0]:
                return None
            z_hat = self._predict_macro_tensor(z_t, g_t)

        self.code_proj.train(was_proj)
        self.macro_predictor.train(was_p1)
        return z_hat.squeeze(0) if (z_sq and g_sq) else z_hat

    def option_probabilities(self, z: Any) -> Any:
        """Return affordance probabilities ``Pi_1(c | z)`` over macro options."""
        if not self.ok or z is None:
            return None
        import torch
        import torch.nn.functional as F

        z_t, z_sq = self._to_batch_tensor(z, self.latent_dim)
        if z_t is None:
            return None
        was_training = self.option_prior.training
        self.option_prior.eval()
        with torch.no_grad():
            probs = F.softmax(self.option_prior(z_t), dim=-1)
        self.option_prior.train(was_training)
        return probs.squeeze(0) if z_sq else probs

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
        import torch.nn.functional as F

        o_t, _ = self._to_batch_tensor(obs, self.obs_dim)
        a_t, _ = self._to_action_batch_tensor(action)
        no_t, _ = self._to_batch_tensor(next_obs, self.obs_dim)
        if o_t is None or a_t is None or no_t is None:
            return None
        with torch.no_grad():
            self._set_train(False)
            z0 = self.encoder(o_t)
            z1 = self.encoder(no_t)
            z_hat = self._predict_step_tensor(z0, a_t)
            return float(F.mse_loss(z_hat, z1).item())

    def train_step(
        self,
        batch_size: Optional[int] = None,
        steps: int = 1,
        *args: Any,
        **kwargs: Any,
    ) -> Optional[Dict[str, Any]]:
        del args, kwargs
        if not self.ok or len(self._buf_1step) < 4:
            return None
        import torch
        import torch.nn.functional as F

        bs = min(int(batch_size or self.batch_size), len(self._buf_1step))
        if bs < 4:
            return None

        self._set_train(True)
        n_steps = max(1, int(steps))
        buf_1 = list(self._buf_1step)
        buf_win = list(self._buf_l0_win)
        buf_m1 = list(self._buf_macro)
        buf_m2 = list(self._buf_macro2)
        buf_sub = list(self._buf_subgoal)

        # Pre-convert buffers to contiguous tensors when running multiple steps
        prestack = n_steps >= 4
        static_idx: Any = None
        event_idx: Any = None
        obs_std: Any = None
        if prestack:
            t1_o0 = torch.tensor([x[0] for x in buf_1], device=self.device, dtype=torch.float32)
            t1_a0 = torch.tensor([x[1] for x in buf_1], device=self.device, dtype=torch.float32)
            t1_o1 = torch.tensor([x[2] for x in buf_1], device=self.device, dtype=torch.float32)
            obs_std = t1_o0.std(dim=0, keepdim=True).clamp(min=0.1)
            # Domain-agnostic 3-strata indices: blocked/static transitions (o0 == o1)
            # and rare state-switch events (top 7% standardized jump) balance nominal steps.
            norm_delta = ((t1_o1 - t1_o0) / obs_std).norm(dim=-1)
            s_idx = torch.where(norm_delta < 1e-4)[0]
            if s_idx.numel() >= 8:
                static_idx = s_idx
            e_thresh = torch.quantile(norm_delta, 0.93)
            e_idx = torch.where(norm_delta >= e_thresh)[0]
            if float(e_thresh.item()) > 1e-4 and e_idx.numel() >= 8:
                event_idx = e_idx
            if len(buf_win) >= 4:
                tw_o = torch.tensor([x[0] for x in buf_win], device=self.device, dtype=torch.float32)
                tw_a = torch.tensor([x[1] for x in buf_win], device=self.device, dtype=torch.float32)
            if len(buf_m1) >= 4:
                tm1_0 = torch.tensor([x[0] for x in buf_m1], device=self.device, dtype=torch.float32)
                tm1_1 = torch.tensor([x[1] for x in buf_m1], device=self.device, dtype=torch.float32)
            if len(buf_m2) >= 4:
                tm2_0 = torch.tensor([x[0] for x in buf_m2], device=self.device, dtype=torch.float32)
                tm2_1 = torch.tensor([x[1] for x in buf_m2], device=self.device, dtype=torch.float32)
                tm2_2 = torch.tensor([x[2] for x in buf_m2], device=self.device, dtype=torch.float32)
            if len(buf_sub) >= 4:
                tsub_0 = torch.tensor([x[0] for x in buf_sub], device=self.device, dtype=torch.float32)
                tsub_g = torch.tensor([x[1] for x in buf_sub], device=self.device, dtype=torch.float32)
                tsub_a = torch.tensor([x[2] for x in buf_sub], device=self.device, dtype=torch.float32)

        last_loss = 0.0
        last_l0 = 0.0
        last_l1 = 0.0
        last_vq = 0.0
        last_prior = 0.0
        last_pol = 0.0
        last_sig = 0.0
        last_active_opts = 0

        all_params = self._all_params()
        s_obs = math.sqrt(float(self.obs_dim))
        s_z = math.sqrt(float(self.latent_dim))

        for _ in range(n_steps):
            # 1. Level-0 1-step dynamics + Batch Isometry + Epps-Pulley SIGReg
            n_st = 0
            n_ev = 0
            if prestack:
                idx1 = torch.randint(0, len(buf_1), (bs,), device=self.device)
                if static_idx is not None and bs >= 16:
                    n_st = bs // 4
                    idx1[:n_st] = static_idx[
                        torch.randint(0, static_idx.shape[0], (n_st,), device=self.device)
                    ]
                if event_idx is not None and bs >= 16:
                    n_ev = bs // 5
                    idx1[n_st : n_st + n_ev] = event_idx[
                        torch.randint(0, event_idx.shape[0], (n_ev,), device=self.device)
                    ]
                o0, a0, o1 = t1_o0[idx1], t1_a0[idx1], t1_o1[idx1]
            else:
                b1 = self._rng.sample(buf_1, bs) if bs < len(buf_1) else buf_1
                o0 = torch.tensor([x[0] for x in b1], device=self.device, dtype=torch.float32)
                a0 = torch.tensor([x[1] for x in b1], device=self.device, dtype=torch.float32)
                o1 = torch.tensor([x[2] for x in b1], device=self.device, dtype=torch.float32)

            z0 = self.encoder(o0)
            z1 = self.encoder(o1)
            z1_hat = self._predict_step_tensor(z0, a0)
            loss_l0 = F.mse_loss(z1_hat, z1)

            # 2-step fixed-point consistency on static/blocked transitions
            if n_st >= 4:
                zs = z0[:n_st]
                as_ = a0[:n_st]
                zs1 = self._predict_step_tensor(zs, as_)
                zs2 = self._predict_step_tensor(zs1, as_)
                loss_l0 = loss_l0 + 0.5 * F.mse_loss(zs2, zs)

            # Batch metric-isometry regularizer on uniform slice prevents encoder
            # shortcut collapse of discontinuous features (walls, keys, doors).
            u_start = n_st + n_ev
            u_o0 = o0[u_start:] if (bs - u_start) >= 4 else o0
            u_z0 = z0[u_start:] if (bs - u_start) >= 4 else z0
            u_z1 = z1[u_start:] if (bs - u_start) >= 4 else z1
            if self.iso_weight > 0.0 and u_o0.shape[0] >= 4:
                o_scale = (
                    obs_std
                    if obs_std is not None
                    else u_o0.std(dim=0, keepdim=True).clamp(min=0.1)
                )
                o_norm = u_o0 / o_scale
                loss_iso = F.mse_loss(
                    torch.cdist(u_z0, u_z0) / s_z,
                    torch.cdist(o_norm, o_norm) / s_obs,
                )
            else:
                loss_iso = z0.new_zeros(())

            # Short multi-step Level-0 rollout consistency
            if len(buf_win) >= 4:
                bw_n = min(max(4, bs // 2), len(buf_win))
                if prestack:
                    idxw = torch.randint(0, len(buf_win), (bw_n,), device=self.device)
                    w_obs, w_act = tw_o[idxw], tw_a[idxw]
                else:
                    bw = self._rng.sample(buf_win, bw_n) if bw_n < len(buf_win) else buf_win
                    w_obs = torch.tensor([x[0] for x in bw], device=self.device, dtype=torch.float32)
                    w_act = torch.tensor([x[1] for x in bw], device=self.device, dtype=torch.float32)
                B_w, T_plus_1, _ = w_obs.shape
                z_seq = self.encoder(w_obs.reshape(-1, self.obs_dim)).reshape(
                    B_w, T_plus_1, self.latent_dim
                )
                z_roll = z_seq[:, 0]
                roll_loss = z0.new_zeros(())
                for t_idx in range(T_plus_1 - 1):
                    z_roll = self._predict_step_tensor(z_roll, w_act[:, t_idx])
                    roll_loss = roll_loss + F.mse_loss(z_roll, z_seq[:, t_idx + 1])
                loss_l0 = loss_l0 + 0.5 * (roll_loss / float(T_plus_1 - 1))

            loss_sig = self._sigreg(torch.cat([u_z0, u_z1], dim=0))

            # 2. Level-1 SimVQ Macro-Option Codebook + Macro Predictor + Affordance Prior
            loss_l1 = z0.new_zeros(())
            loss_vq = z0.new_zeros(())
            loss_prior = z0.new_zeros(())
            active_opts = 0

            if len(buf_m1) >= 4:
                bm_n = min(bs, len(buf_m1))
                if prestack:
                    idxm = torch.randint(0, len(buf_m1), (bm_n,), device=self.device)
                    mo0, mo1 = tm1_0[idxm], tm1_1[idxm]
                else:
                    bm = self._rng.sample(buf_m1, bm_n) if bm_n < len(buf_m1) else buf_m1
                    mo0 = torch.tensor([x[0] for x in bm], device=self.device, dtype=torch.float32)
                    mo1 = torch.tensor([x[1] for x in bm], device=self.device, dtype=torch.float32)

                with torch.no_grad():
                    zm0 = self.encoder(mo0)
                    zm1 = self.encoder(mo1)
                dz_true = zm1 - zm0

                codes = self._codebook()
                dists = torch.cdist(dz_true, codes)
                opt_idx = dists.argmin(dim=-1)
                g_q = codes[opt_idx]
                active_opts = int(torch.unique(opt_idx).numel())

                # Codebook-only VQ loss: codebook tracks true macro displacements
                loss_vq = F.mse_loss(g_q, dz_true)

                # Macro predictor uses quantized code (exact train/test parity)
                zm1_hat = self._predict_macro_tensor(zm0, g_q)
                loss_l1 = F.mse_loss(zm1_hat, zm1)

                # Option affordance prior Pi_1(c | z_t)
                prior_logits = self.option_prior(zm0)
                loss_prior = F.cross_entropy(prior_logits, opt_idx.detach())

                # 2-macro-step autoregressive rollout consistency
                if len(buf_m2) >= 4:
                    bm2_n = min(max(4, bs // 2), len(buf_m2))
                    if prestack:
                        idxm2 = torch.randint(0, len(buf_m2), (bm2_n,), device=self.device)
                        m2_0, m2_1, m2_2 = tm2_0[idxm2], tm2_1[idxm2], tm2_2[idxm2]
                    else:
                        bm2 = self._rng.sample(buf_m2, bm2_n) if bm2_n < len(buf_m2) else buf_m2
                        m2_0 = torch.tensor([x[0] for x in bm2], device=self.device, dtype=torch.float32)
                        m2_1 = torch.tensor([x[1] for x in bm2], device=self.device, dtype=torch.float32)
                        m2_2 = torch.tensor([x[2] for x in bm2], device=self.device, dtype=torch.float32)
                    with torch.no_grad():
                        za = self.encoder(m2_0)
                        zb = self.encoder(m2_1)
                        zc = self.encoder(m2_2)
                    idx01 = torch.cdist(zb - za, codes).argmin(dim=-1)
                    idx12 = torch.cdist(zc - zb, codes).argmin(dim=-1)
                    zb_hat = self._predict_macro_tensor(za, codes[idx01])
                    zc_hat = self._predict_macro_tensor(zb_hat, codes[idx12])
                    loss_l1 = loss_l1 + 0.5 * F.mse_loss(zc_hat, zc)

            # 3. Hindsight goal-conditioned Level-0 policy head (multi-horizon 1..k)
            loss_pol = z0.new_zeros(())
            if len(buf_sub) >= 4:
                bp_n = min(bs, len(buf_sub))
                if prestack:
                    idxp = torch.randint(0, len(buf_sub), (bp_n,), device=self.device)
                    po0, pog, pa = tsub_0[idxp], tsub_g[idxp], tsub_a[idxp]
                else:
                    bp = self._rng.sample(buf_sub, bp_n) if bp_n < len(buf_sub) else buf_sub
                    po0 = torch.tensor([x[0] for x in bp], device=self.device, dtype=torch.float32)
                    pog = torch.tensor([x[1] for x in bp], device=self.device, dtype=torch.float32)
                    pa = torch.tensor([x[2] for x in bp], device=self.device, dtype=torch.float32)
                with torch.no_grad():
                    zp0 = self.encoder(po0)
                    zpg = self.encoder(pog)
                pol_out = self.policy0(torch.cat([zp0, zpg - zp0], dim=-1))
                if self.discrete_actions:
                    loss_pol = F.cross_entropy(pol_out, pa.argmax(dim=-1))
                else:
                    mid = 0.5 * (self.action_high + self.action_low)
                    half = 0.5 * (self.action_high - self.action_low)
                    pred_a = torch.tanh(pol_out) * half + mid
                    loss_pol = F.mse_loss(pred_a, pa)

            loss = (
                self.l0_weight * loss_l0
                + self.iso_weight * loss_iso
                + self.sig_lambda * loss_sig
                + self.macro_weight * loss_l1
                + self.vq_weight * loss_vq
                + self.prior_weight * loss_prior
                + self.policy_weight * loss_pol
            )

            self._opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            self._opt.step()
            self.step += 1

            last_loss = float(loss.item())
            last_l0 = float(loss_l0.item())
            last_l1 = float(loss_l1.item())
            last_vq = float(loss_vq.item())
            last_prior = float(loss_prior.item())
            last_pol = float(loss_pol.item())
            last_sig = float(loss_sig.item())
            last_active_opts = active_opts

        self._set_train(False)
        return {
            "loss": last_loss,
            "l0_mse": last_l0,
            "l1_mse": last_l1,
            "vq_loss": last_vq,
            "prior_loss": last_prior,
            "policy_loss": last_pol,
            "sigreg": last_sig,
            "active_options": last_active_opts,
            "step": self.step,
        }

    # -- Planning (Level-0 Flat & 2-Level Hierarchical) ----------------------
    def reset_plan_state(self) -> None:
        """Clear ephemeral latent revisit history between episodes."""
        self._plan_history.clear()
        self._plan_goal_z = None
        self._plan_mode_tag = None

    def _compute_root_action_penalty(self, z0: Any, zg: Any, mode_tag: str) -> Any:
        """Domain-agnostic latent revisit penalty to break closed-loop limit cycles."""
        import torch

        if not self.discrete_actions:
            return None
        # Auto-reset whenever goal latent or planning mode changes
        if (
            self._plan_goal_z is None
            or self._plan_mode_tag != mode_tag
            or float(((zg - self._plan_goal_z) ** 2).mean().sqrt().item()) > 0.05
        ):
            self._plan_history.clear()
            self._plan_goal_z = zg.detach().clone()
            self._plan_mode_tag = mode_tag
            return None

        if not self._plan_history:
            return None
        pen = [0.0] * self.action_dim
        for pz, pa in self._plan_history:
            if float(((z0 - pz) ** 2).mean().sqrt().item()) < 0.035:
                if 0 <= pa < self.action_dim:
                    pen[pa] += 0.35
        if any(v > 0.0 for v in pen):
            return torch.tensor(pen, device=self.device, dtype=torch.float32)
        return None

    def _plan_level0(
        self,
        z0: Any,
        z_target: Any,
        horizon: int,
        iters: Optional[int] = None,
        samples: Optional[int] = None,
        elites: Optional[int] = None,
        match_any_step: bool = False,
        root_penalty: Any = None,
    ) -> Tuple[List[Any], float]:
        import torch
        import torch.nn.functional as F

        H = max(1, int(horizon))
        n_iters = max(1, int(iters or self.cem_iters))
        N = max(16, int(samples or self.cem_samples))
        K = max(2, min(N, int(elites or self.cem_elites)))

        self._set_train(False)
        z_tgt_b = z_target.unsqueeze(0).expand(N, -1)

        with torch.no_grad():
            if self.discrete_actions:
                # Deduplicated Latent Beam Search for discrete actions: deterministically
                # explores doorways and multi-phase detours (unlike random CEM) while
                # staying faster per plan. Both plan_flat and hierarchical plan share it.
                A = self.action_dim
                H_eff = H + (0 if match_any_step else 2)
                beam_w = max(16, min(64, int(samples or 40)))
                eye_a = torch.eye(A, device=self.device, dtype=torch.float32)
                scale = math.sqrt(float(self.latent_dim))
                kl_h = min(4, H_eff)

                fz = z0.unsqueeze(0)
                f_seqs = torch.empty((1, 0), device=self.device, dtype=torch.long)
                f_nll = torch.zeros(1, device=self.device)
                f_rpen = torch.zeros(1, device=self.device)
                visited = z0.unsqueeze(0)

                best_score = float("inf")
                best_dist_only = float("inf")
                best_seq: List[int] = [0] * H
                dedup = 0.045

                for h_idx in range(H_eff):
                    Fn = fz.shape[0]
                    if self.kl_beta > 0.0 and h_idx < kl_h:
                        z_diff = z_target.unsqueeze(0).expand(Fn, -1) - fz
                        logp = F.log_softmax(
                            self.policy0(torch.cat([fz, z_diff], dim=-1)), dim=-1
                        )
                        cand_nll = (f_nll.unsqueeze(1) - logp).reshape(-1)
                    else:
                        cand_nll = f_nll.unsqueeze(1).expand(Fn, A).reshape(-1)

                    if h_idx == 0 and root_penalty is not None:
                        cand_rpen = root_penalty
                    else:
                        cand_rpen = f_rpen.unsqueeze(1).expand(Fn, A).reshape(-1)

                    z_rep = fz.unsqueeze(1).expand(Fn, A, -1).reshape(Fn * A, -1)
                    a_rep = eye_a.unsqueeze(0).expand(Fn, A, A).reshape(Fn * A, A)
                    cand_z = self._predict_step_tensor(z_rep, a_rep)
                    act_col = (
                        torch.arange(A, device=self.device, dtype=torch.long)
                        .unsqueeze(0)
                        .expand(Fn, A)
                        .reshape(-1, 1)
                    )
                    seq_rep = f_seqs.unsqueeze(1).expand(Fn, A, -1).reshape(Fn * A, -1)
                    cand_seqs = torch.cat([seq_rep, act_col], dim=1)

                    if h_idx == 0:
                        step_d = ((cand_z - z0.unsqueeze(0)) ** 2).mean(dim=-1).sqrt()
                        med = float(step_d.median().item())
                        dedup = max(0.025, min(0.08, 0.70 * med))

                    dists = ((cand_z - z_target.unsqueeze(0)) ** 2).mean(dim=-1).sqrt()
                    time_pen = (0.010 if match_any_step else 0.002) * float(h_idx)
                    scores = dists + time_pen + cand_rpen
                    if self.kl_beta > 0.0:
                        scores = scores + self.kl_beta * (cand_nll / float(min(kl_h, h_idx + 1)))

                    mi = int(scores.argmin().item())
                    if float(scores[mi].item()) < best_score:
                        best_score = float(scores[mi].item())
                        best_dist_only = float(dists[mi].item())
                        s_list = [int(v) for v in cand_seqs[mi].cpu().tolist()]
                        if len(s_list) < H:
                            s_list = s_list + [s_list[-1]] * (H - len(s_list))
                        best_seq = s_list[:H]

                    if h_idx == H_eff - 1:
                        break

                    d_vis = torch.cdist(cand_z, visited).min(dim=1).values / scale
                    nov = torch.where(d_vis >= dedup)[0]
                    if nov.numel() == 0:
                        nov = torch.arange(cand_z.shape[0], device=self.device)
                    ord_g = nov[torch.argsort(scores[nov])]
                    ord_e = nov[torch.argsort(d_vis[nov], descending=True)]
                    merged: List[int] = []
                    seen_set = set()
                    lim = min(int(ord_g.shape[0]), beam_w * 2)
                    for gi, ei in zip(ord_g[:lim].tolist(), ord_e[:lim].tolist()):
                        if gi not in seen_set:
                            seen_set.add(gi)
                            merged.append(gi)
                        if ei not in seen_set:
                            seen_set.add(ei)
                            merged.append(ei)

                    mt = torch.tensor(merged, device=self.device, dtype=torch.long)
                    csub = cand_z[mt]
                    pclose = (torch.cdist(csub, csub) / scale < dedup).cpu().tolist()
                    sel: List[int] = []
                    n_m = len(merged)
                    supp = [False] * n_m
                    for pos, oi in enumerate(merged):
                        if supp[pos]:
                            continue
                        sel.append(oi)
                        if len(sel) >= beam_w:
                            break
                        rc = pclose[pos]
                        for j in range(pos + 1, n_m):
                            if rc[j]:
                                supp[j] = True
                    st_t = torch.tensor(sel, device=self.device, dtype=torch.long)
                    fz = cand_z[st_t]
                    f_seqs = cand_seqs[st_t]
                    f_nll = cand_nll[st_t]
                    f_rpen = cand_rpen[st_t]
                    visited = torch.cat([visited, fz], dim=0)

                return best_seq, best_dist_only

            # Continuous-action Gaussian CEM
            lo = self.action_low
            hi = self.action_high
            mid = 0.5 * (hi + lo)
            half = 0.5 * (hi - lo)
            mean = torch.full((H, self.action_dim), mid, device=self.device, dtype=torch.float32)
            std = torch.full((H, self.action_dim), max(1e-3, half), device=self.device, dtype=torch.float32)

            best_cost = float("inf")
            best_seq = mean.clone()

            for it in range(n_iters):
                noise = torch.randn(N, H, self.action_dim, device=self.device)
                cand = (mean.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(lo, hi)
                if it == 0:
                    # Seed first candidate from policy0 rollout
                    z_pol = z0.unsqueeze(0)
                    z_tgt_1 = z_target.unsqueeze(0)
                    for h_idx in range(H):
                        a_raw = self.policy0(torch.cat([z_pol, z_tgt_1 - z_pol], dim=-1))
                        a_c = (torch.tanh(a_raw) * half + mid).clamp(lo, hi)
                        cand[0, h_idx] = a_c[0]
                        z_pol = self._predict_step_tensor(z_pol, a_c)
                else:
                    cand[0] = best_seq

                z_cur = z0.unsqueeze(0).expand(N, -1)
                min_d = torch.full((N,), float("inf"), device=self.device)
                for h_idx in range(H):
                    z_cur = self._predict_step_tensor(z_cur, cand[:, h_idx, :])
                    d_h = ((z_cur - z_tgt_b) ** 2).mean(dim=-1).sqrt()
                    min_d = torch.minimum(min_d, d_h)
                final_d = d_h
                costs = (
                    0.25 * final_d + 0.75 * min_d
                    if match_any_step
                    else 0.85 * final_d + 0.15 * min_d
                )

                iter_min, iter_idx = torch.min(costs, dim=0)
                if float(iter_min.item()) < best_cost:
                    best_cost = float(iter_min.item())
                    best_seq = cand[iter_idx].clone()

                elite_idx = torch.topk(-costs, K).indices
                elite = cand[elite_idx]
                mean = elite.mean(dim=0)
                std = elite.std(dim=0, unbiased=False).clamp(min=1e-3)

            return [[float(v) for v in row] for row in best_seq.clamp(lo, hi).cpu().tolist()], best_cost

    def _plan_level1(
        self,
        z0: Any,
        z_goal: Any,
        macro_horizon: Optional[int] = None,
        beam_width: Optional[int] = None,
        branch_k: Optional[int] = None,
        min_option_prob: Optional[float] = None,
        dedup_rms: Optional[float] = None,
    ) -> Tuple[float, int, int, Any]:
        """Deduplicated latent frontier search in Level-1 macro space."""
        import torch
        import torch.nn.functional as F

        H_m = max(1, int(macro_horizon or self.macro_horizon))
        W = max(4, int(beam_width or self.macro_beam_width))
        B_k = max(2, min(self.num_options, int(branch_k or self.macro_branch_k)))
        p_min = self.min_option_prob if min_option_prob is None else float(min_option_prob)
        d_rms = self.dedup_rms if dedup_rms is None else float(dedup_rms)
        scale = math.sqrt(float(self.latent_dim))

        self._set_train(False)
        with torch.no_grad():
            codes = self._codebook()
            frontier_z = z0.unsqueeze(0)  # [1, D]
            frontier_first_opt = torch.zeros(1, device=self.device, dtype=torch.long)
            frontier_first_z1 = z0.unsqueeze(0)
            visited_z = z0.unsqueeze(0)

            best_dist = float(((z0 - z_goal) ** 2).mean().sqrt().item())
            best_depth = 0
            best_first_opt = 0
            best_first_z1 = z0.clone()

            for depth in range(1, H_m + 1):
                if frontier_z.shape[0] == 0:
                    break
                logits = self.option_prior(frontier_z)
                probs = F.softmax(logits, dim=-1)
                top_probs, top_opts = torch.topk(probs, B_k, dim=-1)

                keep = (top_probs >= p_min) & (top_probs >= 0.18 * top_probs[:, :1])
                keep[:, 0] = True
                src_idx, slot_idx = torch.where(keep)
                if src_idx.numel() == 0:
                    break

                cand_opts = top_opts[src_idx, slot_idx]
                cand_z_prev = frontier_z[src_idx]
                cand_g = codes[cand_opts]
                cand_z_next = self._predict_macro_tensor(cand_z_prev, cand_g)

                dists = ((cand_z_next - z_goal.unsqueeze(0)) ** 2).mean(dim=-1).sqrt()

                if depth == 1:
                    cand_first_opt = cand_opts
                    cand_first_z1 = cand_z_next
                else:
                    cand_first_opt = frontier_first_opt[src_idx]
                    cand_first_z1 = frontier_first_z1[src_idx]

                min_val, min_i = torch.min(dists, dim=0)
                if float(min_val.item()) < best_dist:
                    best_dist = float(min_val.item())
                    best_depth = depth
                    best_first_opt = int(cand_first_opt[min_i].item())
                    best_first_z1 = cand_first_z1[min_i].clone()
                    if best_dist <= self.goal_rms_tol:
                        break

                # Filter out states already covered in visited_z
                d_vis = torch.cdist(cand_z_next, visited_z).min(dim=1).values / scale
                novel_idx = torch.where(d_vis >= d_rms)[0]
                if novel_idx.numel() == 0:
                    break

                # Interleave closest-to-goal (exploitation) and farthest-from-visited (exploration)
                # so multi-room detours away from the goal are never pruned prematurely.
                n_dists = dists[novel_idx]
                n_nov = d_vis[novel_idx]
                order_goal = novel_idx[torch.argsort(n_dists)]
                order_expl = novel_idx[torch.argsort(n_nov, descending=True)]

                merged_order: List[int] = []
                seen_set = set()
                half_lim = min(len(order_goal), W * 3)
                g_list = order_goal[:half_lim].tolist()
                e_list = order_expl[:half_lim].tolist()
                for gi, ei in zip(g_list, e_list):
                    if gi not in seen_set:
                        seen_set.add(gi)
                        merged_order.append(gi)
                    if ei not in seen_set:
                        seen_set.add(ei)
                        merged_order.append(ei)

                # Greedy pairwise spacing via one batched cdist call
                merged_t = torch.tensor(merged_order, device=self.device, dtype=torch.long)
                cand_sub = cand_z_next[merged_t]
                pair_close = (torch.cdist(cand_sub, cand_sub) / scale < d_rms).cpu().tolist()
                selected: List[int] = []
                n_merged = len(merged_order)
                suppressed = [False] * n_merged
                for pos, orig_idx in enumerate(merged_order):
                    if suppressed[pos]:
                        continue
                    selected.append(orig_idx)
                    if len(selected) >= W:
                        break
                    row_close = pair_close[pos]
                    for j in range(pos + 1, n_merged):
                        if row_close[j]:
                            suppressed[j] = True

                if not selected:
                    break

                sel_t = torch.tensor(selected, device=self.device, dtype=torch.long)
                frontier_z = cand_z_next[sel_t]
                frontier_first_opt = cand_first_opt[sel_t]
                frontier_first_z1 = cand_first_z1[sel_t]
                visited_z = torch.cat([visited_z, frontier_z], dim=0)

        return best_dist, best_depth, best_first_opt, best_first_z1

    def plan_flat(
        self,
        obs: Any,
        goal_obs: Any = None,
        horizon: Optional[int] = None,
        iters: Optional[int] = None,
        samples: Optional[int] = None,
        elites: Optional[int] = None,
        **kwargs: Any,
    ) -> List[Any]:
        """Flat Level-0 CEM/MPC planning directly toward ``goal_obs`` (ablation baseline)."""
        if goal_obs is None and "goal" in kwargs:
            goal_obs = kwargs.pop("goal")
        del kwargs
        if not self.ok or goal_obs is None:
            return []
        z0 = self.encode(obs)
        zg = self.encode(goal_obs)
        if z0 is None or zg is None:
            return []
        H = max(1, int(horizon or self.flat_horizon))
        root_pen = self._compute_root_action_penalty(z0, zg, "flat")
        seq, cost = self._plan_level0(
            z0,
            zg,
            horizon=H,
            iters=iters,
            samples=samples,
            elites=elites,
            match_any_step=True,
            root_penalty=root_pen,
        )
        if self.discrete_actions and seq:
            self._plan_history.append((z0.detach(), int(seq[0])))
        self.last_plan_info = {
            "mode": "flat",
            "horizon": H,
            "cost": cost,
        }
        return seq

    def plan(
        self,
        obs: Any,
        goal_obs: Any = None,
        horizon: Optional[int] = None,
        flat_only: bool = False,
        macro_horizon: Optional[int] = None,
        iters: Optional[int] = None,
        samples: Optional[int] = None,
        elites: Optional[int] = None,
        **kwargs: Any,
    ) -> List[Any]:
        """Plan primitive actions toward ``goal_obs`` using 2-level H-JEPA or flat Level-0."""
        if goal_obs is None and "goal" in kwargs:
            goal_obs = kwargs.pop("goal")
        if flat_only:
            return self.plan_flat(
                obs,
                goal_obs=goal_obs,
                horizon=horizon,
                iters=iters,
                samples=samples,
                elites=elites,
                **kwargs,
            )
        if not self.ok or goal_obs is None:
            return []

        z0 = self.encode(obs)
        zg = self.encode(goal_obs)
        if z0 is None or zg is None:
            return []

        root_pen = self._compute_root_action_penalty(z0, zg, "hierarchical")

        # If goal is already reachable within 1 macro stride, reach it directly with Level-0
        direct_seq, direct_cost = self._plan_level0(
            z0,
            zg,
            horizon=self.macro_stride,
            iters=iters,
            samples=samples,
            elites=elites,
            match_any_step=True,
            root_penalty=root_pen,
        )
        if direct_cost <= self.direct_goal_rms:
            if self.discrete_actions and direct_seq:
                self._plan_history.append((z0.detach(), int(direct_seq[0])))
            self.last_plan_info = {
                "mode": "direct_level0",
                "direct_cost": direct_cost,
                "effective_horizon": self.macro_stride,
            }
            return direct_seq

        if macro_horizon is None:
            if horizon is not None:
                H_m = max(2, int(math.ceil(float(horizon) / float(self.macro_stride))))
            else:
                H_m = self.macro_horizon
        else:
            H_m = max(1, int(macro_horizon))

        best_dist, best_depth, best_opt, z_subgoal = self._plan_level1(
            z0,
            zg,
            macro_horizon=H_m,
            beam_width=kwargs.get("beam_width"),
            branch_k=kwargs.get("branch_k"),
            min_option_prob=kwargs.get("min_option_prob"),
            dedup_rms=kwargs.get("dedup_rms"),
        )

        if best_depth <= 1 and direct_cost <= best_dist:
            if self.discrete_actions and direct_seq:
                self._plan_history.append((z0.detach(), int(direct_seq[0])))
            self.last_plan_info = {
                "mode": "direct_level0",
                "direct_cost": direct_cost,
                "macro_depth": best_depth,
                "macro_dist": best_dist,
                "effective_horizon": self.macro_stride,
            }
            return direct_seq

        sub_seq, sub_cost = self._plan_level0(
            z0,
            z_subgoal,
            horizon=self.macro_stride,
            iters=iters,
            samples=samples,
            elites=elites,
            match_any_step=False,
            root_penalty=root_pen,
        )
        if self.discrete_actions and sub_seq:
            self._plan_history.append((z0.detach(), int(sub_seq[0])))
        self.last_plan_info = {
            "mode": "hierarchical",
            "macro_depth": best_depth,
            "macro_dist": best_dist,
            "first_option": best_opt,
            "subgoal_cost": sub_cost,
            "direct_cost": direct_cost,
            "effective_horizon": best_depth * self.macro_stride,
        }
        return sub_seq

    # -- Persistence ---------------------------------------------------------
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
                    "macro_stride": self.macro_stride,
                    "num_options": self.num_options,
                    "discrete_actions": self.discrete_actions,
                    "sig_lambda": self.sig_lambda,
                    "sig_m": self.sig_m,
                    "sig_t": self.sig_t,
                    "lr": self.lr,
                    "seed": self.seed,
                },
                "encoder": {k: v.detach().cpu() for k, v in self.encoder.state_dict().items()},
                "predictor0": {k: v.detach().cpu() for k, v in self.predictor0.state_dict().items()},
                "code_proj": {k: v.detach().cpu() for k, v in self.code_proj.state_dict().items()},
                "raw_codes": self._raw_codes.detach().cpu(),
                "macro_predictor": {
                    k: v.detach().cpu() for k, v in self.macro_predictor.state_dict().items()
                },
                "option_prior": {
                    k: v.detach().cpu() for k, v in self.option_prior.state_dict().items()
                },
                "policy0": {k: v.detach().cpu() for k, v in self.policy0.state_dict().items()},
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
                or int(cfg.get("macro_stride", self.macro_stride)) != self.macro_stride
                or int(cfg.get("num_options", self.num_options)) != self.num_options
                or bool(cfg.get("discrete_actions", self.discrete_actions)) != self.discrete_actions
            ):
                return False
            self.encoder.load_state_dict(payload["encoder"])
            self.predictor0.load_state_dict(payload["predictor0"])
            self.code_proj.load_state_dict(payload["code_proj"])
            if "raw_codes" in payload:
                self._raw_codes = payload["raw_codes"].to(self.device)
            self.macro_predictor.load_state_dict(payload["macro_predictor"])
            self.option_prior.load_state_dict(payload["option_prior"])
            self.policy0.load_state_dict(payload["policy0"])
            if "sig_dirs" in payload:
                self._sig_dirs = payload["sig_dirs"].to(self.device)
            if "sig_t" in payload:
                self._sig_t = payload["sig_t"].to(self.device)
            self.step = int(payload.get("step", 0))
            self._set_train(False)
            return True
        except Exception:
            return False
