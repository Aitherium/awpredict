"""Object-slot C-JEPA world model for ``awpredict``.

Provides ``SlotJEPAWorldModel`` (permutation-equivariant per-slot encoder with
Epps-Pulley SIGReg, sparse sigmoid-gated pairwise slot-interaction predictor,
Kalman-style latent belief filter for multi-step occlusion permanence, C-JEPA
object-level masking, and slot-focused goal-conditioned CEM planning) and
``extract_grid_slots`` for 2D sprite grids.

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
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple


def extract_grid_slots(
    grid: Any,
    max_slots: int = 8,
    background: int = 0,
) -> Tuple[List[List[float]], List[float]]:
    """Extract normalized object-slot vectors from a 2D integer sprite grid.

    Segments 4-connected non-background components of equal color/ID and emits
    a 6-dimensional slot descriptor ``[cx, cy, w, h, area_frac, color_norm]``
    plus a binary visibility/presence mask of length ``max_slots``.
    """
    if hasattr(grid, "detach") and callable(grid.detach):
        grid = grid.detach().cpu().tolist()
    elif hasattr(grid, "tolist") and callable(grid.tolist):
        grid = grid.tolist()

    cap = max(1, int(max_slots))
    empty_slots = [[0.0] * 6 for _ in range(cap)]
    empty_vis = [0.0] * cap

    if not isinstance(grid, (list, tuple)) or not grid:
        return empty_slots, empty_vis
    if not isinstance(grid[0], (list, tuple)) or not grid[0]:
        return empty_slots, empty_vis

    H = len(grid)
    W = len(grid[0])
    bg = int(background)

    visited = [[False] * W for _ in range(H)]
    components: List[Tuple[int, int, int, int, List[float]]] = []

    for r0 in range(H):
        row = grid[r0]
        if len(row) != W:
            return empty_slots, empty_vis
        for c0 in range(W):
            if visited[r0][c0]:
                continue
            val = int(row[c0])
            visited[r0][c0] = True
            if val == bg:
                continue

            stack = [(r0, c0)]
            sum_r = 0.0
            sum_c = 0.0
            min_r = r0
            max_r = r0
            min_c = c0
            max_c = c0
            count = 0

            while stack:
                r, c = stack.pop()
                count += 1
                sum_r += r
                sum_c += c
                if r < min_r:
                    min_r = r
                if r > max_r:
                    max_r = r
                if c < min_c:
                    min_c = c
                if c > max_c:
                    max_c = c
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W and not visited[nr][nc]:
                        if int(grid[nr][nc]) == val:
                            visited[nr][nc] = True
                            stack.append((nr, nc))

            cx = (sum_c / count + 0.5) / float(W)
            cy = (sum_r / count + 0.5) / float(H)
            w = float(max_c - min_c + 1) / float(W)
            h = float(max_r - min_r + 1) / float(H)
            area = float(count) / float(H * W)
            color_norm = float(val) / 10.0
            feat = [cx, cy, w, h, area, color_norm]
            components.append((val, -count, min_r, min_c, feat))

    components.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    slots: List[List[float]] = []
    vis: List[float] = []
    for _, _, _, _, feat in components[:cap]:
        slots.append(feat)
        vis.append(1.0)
    while len(slots) < cap:
        slots.append([0.0] * 6)
        vis.append(0.0)
    return slots, vis


def _build_slot_modules(
    slot_obs_dim: int,
    action_dim: int,
    slot_dim: int,
    hidden_dim: int,
    num_heads: int,
    device: Any,
) -> Tuple[Any, Any, Any]:
    """Lazily construct PyTorch modules so importing ``slot_jepa`` stays torch-free."""
    import torch
    import torch.nn as nn

    class _SlotEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("obs_mean", torch.zeros(slot_obs_dim))
            self.register_buffer("obs_std", torch.ones(slot_obs_dim))
            self.register_buffer("obs_updates", torch.zeros((), dtype=torch.long))
            self.skip = nn.Linear(slot_obs_dim, slot_dim)
            self.net = nn.Sequential(
                nn.Linear(slot_obs_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, slot_dim),
            )
            self.norm = nn.LayerNorm(slot_dim)

        def update_stats(self, x_vis: Any) -> None:
            """Update shared per-feature input stats during early training (frozen after warmup)."""
            if x_vis.shape[0] < 4 or int(self.obs_updates.item()) >= 40:
                return
            with torch.no_grad():
                m = x_vis.mean(dim=0)
                s = x_vis.std(dim=0, unbiased=False).clamp(min=1e-2)
                if int(self.obs_updates.item()) == 0:
                    self.obs_mean.copy_(m)
                    self.obs_std.copy_(s)
                else:
                    self.obs_mean.mul_(0.9).add_(m, alpha=0.1)
                    self.obs_std.mul_(0.9).add_(s, alpha=0.1)
                self.obs_updates.add_(1)

        def forward(self, x: Any) -> Any:
            xn = (x - self.obs_mean) / self.obs_std
            return self.norm(self.skip(xn) + 0.5 * self.net(xn))

    class _SlotBeliefUpdater(nn.Module):
        """Kalman-like latent belief update: carries prediction strictly when occluded."""

        def __init__(self) -> None:
            super().__init__()
            self.gate_net = nn.Sequential(
                nn.Linear(slot_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, slot_dim),
            )
            nn.init.constant_(self.gate_net[-1].bias, 2.0)

        def forward(self, s_pred: Any, s_obs: Any, visible: Any) -> Any:
            vis = visible.unsqueeze(-1).clamp(0.0, 1.0)
            gain = vis * torch.sigmoid(self.gate_net(torch.cat([s_pred, s_obs], dim=-1)))
            return s_pred + gain * (s_obs - s_pred)

    class _SlotInteractionPredictor(nn.Module):
        """Action-gated self-dynamics + sparse sigmoid-gated pairwise Transformer block."""

        def __init__(self) -> None:
            super().__init__()
            self.num_heads = max(1, int(num_heads))
            self.head_dim = max(4, (slot_dim + self.num_heads - 1) // self.num_heads)
            self.attn_dim = self.num_heads * self.head_dim

            self.slot_mask_token = nn.Parameter(torch.randn(1, 1, slot_dim) * 0.05)

            gate_hidden = max(16, hidden_dim // 2)
            self.act_gate = nn.Sequential(
                nn.Linear(slot_dim, gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, 1),
            )

            self.self_mlp = nn.Sequential(
                nn.Linear(slot_dim + action_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, slot_dim),
            )

            self.norm_q = nn.LayerNorm(slot_dim)
            self.norm_k = nn.LayerNorm(slot_dim)
            self.q_proj = nn.Linear(slot_dim, self.attn_dim)
            self.k_proj = nn.Linear(slot_dim + action_dim, self.attn_dim)
            self.v_proj = nn.Linear(slot_dim + action_dim, self.attn_dim)
            self.q_rel = nn.Linear(slot_dim, self.attn_dim)
            self.gate_bias = nn.Parameter(torch.full((1, self.num_heads, 1, 1), -2.5))

            self.inter_ffn = nn.Sequential(
                nn.Linear(slot_dim + self.attn_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, slot_dim),
            )

        def forward(
            self,
            slots: Any,
            action: Any,
            active_mask: Any = None,
            return_gates: bool = False,
        ) -> Any:
            B, N, _ = slots.shape
            a_exp = action.unsqueeze(1).expand(B, N, -1)
            a_gate = torch.sigmoid(self.act_gate(slots))
            a_hard = torch.relu(a_gate - 0.20) / 0.80
            a_gate_sparse = a_hard + 0.1 * (a_gate - a_gate.detach())
            a_eff = a_gate_sparse * a_exp

            delta_self = self.self_mlp(torch.cat([slots, a_eff], dim=-1))

            if N > 1:
                H = self.num_heads
                dh = self.head_dim
                q = self.q_proj(self.norm_q(slots)).view(B, N, H, dh).transpose(1, 2)
                sender_in = torch.cat([self.norm_k(slots), a_eff], dim=-1)
                k = self.k_proj(sender_in).view(B, N, H, dh).transpose(1, 2)
                v = self.v_proj(sender_in).view(B, N, H, dh).transpose(1, 2)

                logits = (
                    torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(dh))
                    + self.gate_bias
                )
                eye = torch.eye(N, device=slots.device, dtype=torch.bool).view(1, 1, N, N)
                pair_mask = (~eye).to(dtype=slots.dtype)
                if active_mask is not None:
                    send_m = (active_mask > 0.5).to(dtype=slots.dtype).view(B, 1, 1, N)
                    recv_m = (active_mask > 0.5).to(dtype=slots.dtype).view(B, 1, N, 1)
                    pair_mask = pair_mask * send_m * recv_m

                raw_gates = torch.sigmoid(logits) * pair_mask
                tau = 0.22
                hard_gates = torch.relu(raw_gates - tau) / (1.0 - tau)
                gates = hard_gates + 0.1 * (raw_gates - raw_gates.detach())
                agg_v = (
                    torch.matmul(gates, v)
                    .transpose(1, 2)
                    .reshape(B, N, self.attn_dim)
                )
                g_mass = gates.sum(dim=-1).transpose(1, 2)  # [B, N, H]
                q_r = self.q_rel(slots).view(B, N, H, dh)
                rel_msg = (g_mass.unsqueeze(-1) * q_r).reshape(B, N, self.attn_dim) - agg_v
                g_slot = g_mass.sum(dim=-1, keepdim=True).clamp(max=1.0)

                delta_inter = g_slot * self.inter_ffn(
                    torch.cat([slots, agg_v, rel_msg], dim=-1)
                )
            else:
                raw_gates = slots.new_zeros((B, self.num_heads, N, N))
                gates = raw_gates
                delta_inter = slots.new_zeros(slots.shape)

            s_next = slots + delta_self + delta_inter
            if active_mask is not None:
                m = active_mask.unsqueeze(-1)
                s_next = slots * (1.0 - m) + s_next * m

            if return_gates:
                return s_next, raw_gates, a_gate
            return s_next

    encoder = _SlotEncoder().to(device)
    predictor = _SlotInteractionPredictor().to(device)
    belief_updater = _SlotBeliefUpdater().to(device)
    return encoder, predictor, belief_updater


class SlotJEPAWorldModel:
    """Object-slot C-JEPA world model with occlusion permanence & clutter invariance."""

    ok: bool = False

    def __init__(
        self,
        slot_obs_dim: int,
        action_dim: int,
        slot_dim: int = 32,
        hidden_dim: int = 64,
        num_heads: int = 4,
        max_slots: int = 16,
        sig_lambda: float = 0.5,
        sig_m: int = 64,
        sig_t: int = 16,
        object_mask_prob: float = 0.25,
        rollout_steps: int = 4,
        rollout_weight: float = 1.0,
        sparsity_lambda: float = 1e-3,
        lr: float = 1e-3,
        batch_size: int = 64,
        buffer_size: int = 20000,
        cem_horizon: int = 8,
        cem_iters: int = 10,
        cem_samples: int = 192,
        cem_elites: int = 24,
        action_low: float = -1.0,
        action_high: float = 1.0,
        device: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        self.slot_obs_dim = int(slot_obs_dim)
        self.action_dim = int(action_dim)
        self.slot_dim = int(slot_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.max_slots = int(max_slots)
        self.sig_lambda = float(sig_lambda)
        self.sig_m = int(sig_m)
        self.sig_t = int(sig_t)
        self.object_mask_prob = float(object_mask_prob)
        self.rollout_steps = int(rollout_steps)
        self.rollout_weight = float(rollout_weight)
        self.sparsity_lambda = float(sparsity_lambda)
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
            Tuple[List[List[float]], List[float], List[float], List[List[float]], List[float]]
        ] = collections.deque(maxlen=self.buffer_size)
        self._episodes: Deque[
            Tuple[List[List[List[float]]], List[List[float]], List[List[float]]]
        ] = collections.deque(maxlen=2048)
        self._cur_ep_obs: List[List[List[float]]] = []
        self._cur_ep_vis: List[List[float]] = []
        self._cur_ep_act: List[List[float]] = []

        self.step: int = 0
        self.ok: bool = False
        self.device: Any = None
        self.encoder: Any = None
        self.predictor: Any = None
        self.belief_updater: Any = None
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

        torch.manual_seed(self.seed)
        if self._requested_device:
            self.device = torch.device(self._requested_device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.encoder, self.predictor, self.belief_updater = _build_slot_modules(
            slot_obs_dim=self.slot_obs_dim,
            action_dim=self.action_dim,
            slot_dim=self.slot_dim,
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            device=self.device,
        )

        params = (
            list(self.encoder.parameters())
            + list(self.predictor.parameters())
            + list(self.belief_updater.parameters())
        )
        self._opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=1e-4)

        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        dirs = torch.randn(self.slot_dim, self.sig_m, generator=gen)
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

    def _parse_single_obs(
        self,
        obs: Any,
        visible: Any = None,
    ) -> Tuple[Optional[List[List[float]]], Optional[List[float]]]:
        """Convert structured slots, dict, tuple, flat vector, or 2D grid to (slots, vis)."""
        if obs is None:
            return None, None

        vis_raw = visible
        raw = obs

        if isinstance(raw, dict):
            if "grid" in raw:
                slots, grid_vis = extract_grid_slots(raw["grid"], max_slots=self.max_slots)
                if self.slot_obs_dim != 6:
                    return None, None
                if vis_raw is None:
                    vis_raw = raw.get("visible", grid_vis)
                return slots, self._parse_vis_list(vis_raw, len(slots))
            if "slots" not in raw:
                return None, None
            if vis_raw is None:
                vis_raw = raw.get("visible")
            raw = raw["slots"]
        elif (
            isinstance(raw, tuple)
            and len(raw) == 2
            and not isinstance(raw[0], (int, float))
        ):
            first, second = raw
            if hasattr(first, "tolist") and callable(first.tolist):
                first = first.tolist()
            if hasattr(second, "tolist") and callable(second.tolist):
                second = second.tolist()
            if (
                isinstance(first, (list, tuple))
                and first
                and isinstance(first[0], (list, tuple))
                and isinstance(second, (list, tuple))
                and len(second) == len(first)
                and (not second or not isinstance(second[0], (list, tuple)))
            ):
                raw = first
                if vis_raw is None:
                    vis_raw = second

        if hasattr(raw, "detach") and callable(raw.detach):
            raw = raw.detach().cpu().tolist()
        elif hasattr(raw, "tolist") and callable(raw.tolist):
            raw = raw.tolist()

        if not isinstance(raw, (list, tuple)) or not raw:
            return None, None

        # 1D flat observation -> reshape to [N, slot_obs_dim]
        if isinstance(raw[0], (int, float)):
            if len(raw) % self.slot_obs_dim != 0:
                return None, None
            n_slots = len(raw) // self.slot_obs_dim
            slots = []
            for i in range(n_slots):
                chunk = [float(v) for v in raw[i * self.slot_obs_dim : (i + 1) * self.slot_obs_dim]]
                if not all(math.isfinite(v) for v in chunk):
                    return None, None
                slots.append(chunk)
            vis = self._parse_vis_list(vis_raw, n_slots)
            return (slots, vis) if vis is not None else (None, None)

        # 2D matrix: either [N, slot_obs_dim] or integer sprite grid
        if isinstance(raw[0], (list, tuple)):
            if raw[0] and isinstance(raw[0][0], (list, tuple)):
                return None, None
            cols = len(raw[0])
            if cols != self.slot_obs_dim:
                if self.slot_obs_dim == 6 and all(
                    isinstance(v, int) for row in raw for v in row
                ):
                    slots, grid_vis = extract_grid_slots(raw, max_slots=self.max_slots)
                    vis = self._parse_vis_list(
                        vis_raw if vis_raw is not None else grid_vis, len(slots)
                    )
                    return (slots, vis) if vis is not None else (None, None)
                return None, None

            slots = []
            for row in raw:
                if len(row) != self.slot_obs_dim:
                    return None, None
                try:
                    vec = [float(v) for v in row]
                except (TypeError, ValueError):
                    return None, None
                if not all(math.isfinite(v) for v in vec):
                    return None, None
                slots.append(vec)
            vis = self._parse_vis_list(vis_raw, len(slots))
            return (slots, vis) if vis is not None else (None, None)

        return None, None

    def _parse_vis_list(self, vis: Any, n_slots: int) -> Optional[List[float]]:
        if vis is None:
            return [1.0] * n_slots
        if hasattr(vis, "detach") and callable(vis.detach):
            vis = vis.detach().cpu().tolist()
        elif hasattr(vis, "tolist") and callable(vis.tolist):
            vis = vis.tolist()
        if not isinstance(vis, (list, tuple)) or len(vis) != n_slots:
            return None
        try:
            out = [1.0 if float(v) > 0.5 else 0.0 for v in vis]
        except (TypeError, ValueError):
            return None
        return out

    def _obs_to_batch_tensor(
        self,
        obs: Any,
        visible: Any = None,
    ) -> Tuple[Any, Any, bool]:
        """Return (slots_tensor [B, N, D], vis_tensor [B, N], squeeze_batch)."""
        import torch

        if torch.is_tensor(obs):
            t = obs.to(device=self.device, dtype=torch.float32)
            if t.ndim == 2 and t.shape[1] == self.slot_obs_dim and torch.isfinite(t).all():
                vis_l = self._parse_vis_list(visible, t.shape[0])
                if vis_l is None:
                    return None, None, False
                v_t = torch.tensor([vis_l], device=self.device, dtype=torch.float32)
                return t.unsqueeze(0), v_t, True
            if (
                t.ndim == 3
                and t.shape[0] > 0
                and t.shape[2] == self.slot_obs_dim
                and torch.isfinite(t).all()
            ):
                if visible is None:
                    v_t = torch.ones((t.shape[0], t.shape[1]), device=self.device, dtype=torch.float32)
                elif torch.is_tensor(visible):
                    v_t = (visible.to(device=self.device, dtype=torch.float32) > 0.5).float()
                    if v_t.ndim == 1:
                        v_t = v_t.unsqueeze(0).expand(t.shape[0], -1)
                else:
                    return None, None, False
                return t, v_t, False

        slots, vis_l = self._parse_single_obs(obs, visible=visible)
        if slots is not None and vis_l is not None:
            s_t = torch.tensor([slots], device=self.device, dtype=torch.float32)
            v_t = torch.tensor([vis_l], device=self.device, dtype=torch.float32)
            return s_t, v_t, True

        # Batched list of observations
        if isinstance(obs, (list, tuple)) and obs:
            parsed = [self._parse_single_obs(item) for item in obs]
            if all(p[0] is not None for p in parsed):
                n0 = len(parsed[0][0])
                if all(len(p[0]) == n0 for p in parsed):
                    s_t = torch.tensor([p[0] for p in parsed], device=self.device, dtype=torch.float32)
                    v_t = torch.tensor([p[1] for p in parsed], device=self.device, dtype=torch.float32)
                    return s_t, v_t, False

        return None, None, False

    def _latent_to_batch_tensor(self, z: Any) -> Tuple[Any, bool]:
        import torch

        if z is None:
            return None, False
        if torch.is_tensor(z):
            t = z.to(device=self.device, dtype=torch.float32)
            if t.ndim == 2 and t.shape[1] == self.slot_dim and torch.isfinite(t).all():
                return t.unsqueeze(0), True
            if (
                t.ndim == 3
                and t.shape[0] > 0
                and t.shape[2] == self.slot_dim
                and torch.isfinite(t).all()
            ):
                return t, False
            return None, False
        if hasattr(z, "tolist") and callable(z.tolist):
            z = z.tolist()
        if isinstance(z, (list, tuple)) and z:
            if isinstance(z[0], (list, tuple)) and z[0]:
                if isinstance(z[0][0], (list, tuple)):
                    t = torch.tensor(z, device=self.device, dtype=torch.float32)
                    if t.ndim == 3 and t.shape[2] == self.slot_dim and torch.isfinite(t).all():
                        return t, False
                    return None, False
                t = torch.tensor([z], device=self.device, dtype=torch.float32)
                if t.ndim == 3 and t.shape[2] == self.slot_dim and torch.isfinite(t).all():
                    return t, True
        return None, False

    def _action_to_batch_tensor(self, action: Any) -> Tuple[Any, bool]:
        import torch

        if action is None:
            return None, False
        if torch.is_tensor(action):
            t = action.to(device=self.device, dtype=torch.float32)
            if t.ndim == 1 and t.shape[0] == self.action_dim and torch.isfinite(t).all():
                return t.unsqueeze(0), True
            if (
                t.ndim == 2
                and t.shape[0] > 0
                and t.shape[1] == self.action_dim
                and torch.isfinite(t).all()
            ):
                return t, False
            return None, False
        if hasattr(action, "tolist") and callable(action.tolist):
            action = action.tolist()
        if isinstance(action, (list, tuple)) and action:
            if isinstance(action[0], (list, tuple)):
                rows = [self._to_vec(r, self.action_dim) for r in action]
                if any(r is None for r in rows):
                    return None, False
                return torch.tensor(rows, device=self.device, dtype=torch.float32), False
            vec = self._to_vec(action, self.action_dim)
            if vec is not None:
                return torch.tensor([vec], device=self.device, dtype=torch.float32), True
        elif isinstance(action, (int, float)) and self.action_dim == 1:
            return torch.tensor([[float(action)]], device=self.device, dtype=torch.float32), True
        return None, False

    @staticmethod
    def _slots_close(a: List[List[float]], b: List[List[float]], tol: float = 1e-5) -> bool:
        if len(a) != len(b):
            return False
        for ra, rb in zip(a, b):
            if len(ra) != len(rb):
                return False
            for va, vb in zip(ra, rb):
                if abs(va - vb) > tol:
                    return False
        return True

    def _flush_episode(self) -> None:
        if len(self._cur_ep_act) >= 2:
            self._episodes.append(
                (list(self._cur_ep_obs), list(self._cur_ep_vis), list(self._cur_ep_act))
            )
        self._cur_ep_obs.clear()
        self._cur_ep_vis.clear()
        self._cur_ep_act.clear()

    def observe(
        self,
        obs: Any,
        action: Any,
        next_obs: Any,
        *args: Any,
        visible: Any = None,
        next_visible: Any = None,
        done: bool = False,
        **kwargs: Any,
    ) -> bool:
        del args, kwargs
        if not self.ok:
            return False
        s0, v0 = self._parse_single_obs(obs, visible=visible)
        a = self._to_vec(action, self.action_dim)
        s1, v1 = self._parse_single_obs(next_obs, visible=next_visible)
        if s0 is None or v0 is None or a is None or s1 is None or v1 is None:
            return False
        if len(s0) != len(s1):
            return False

        self._buf.append((s0, v0, a, s1, v1))

        # Auto-chain consecutive transitions into episodes for multi-step rollout training
        if (
            self._cur_ep_obs
            and self._slots_close(self._cur_ep_obs[-1], s0)
            and self._cur_ep_vis[-1] == v0
        ):
            self._cur_ep_act.append(a)
            self._cur_ep_obs.append(s1)
            self._cur_ep_vis.append(v1)
        else:
            self._flush_episode()
            self._cur_ep_obs = [s0, s1]
            self._cur_ep_vis = [v0, v1]
            self._cur_ep_act = [a]

        if done or len(self._cur_ep_act) >= 64:
            self._flush_episode()
        return True

    def observe_episode(
        self,
        obs_seq: Sequence[Any],
        action_seq: Sequence[Any],
        visible_seq: Optional[Sequence[Any]] = None,
    ) -> int:
        """Record a full sequence of transitions into both transition and episode buffers."""
        if not self.ok or len(obs_seq) < 2 or len(action_seq) < len(obs_seq) - 1:
            return 0
        self._flush_episode()
        added = 0
        n_steps = len(obs_seq) - 1
        for t in range(n_steps):
            v0 = visible_seq[t] if visible_seq is not None else None
            v1 = visible_seq[t + 1] if visible_seq is not None else None
            ok = self.observe(
                obs_seq[t],
                action_seq[t],
                obs_seq[t + 1],
                visible=v0,
                next_visible=v1,
                done=(t == n_steps - 1),
            )
            if ok:
                added += 1
        return added

    def encode(self, obs: Any, cond: Any = None) -> Any:
        del cond
        if not self.ok:
            return None
        import torch

        s_t, _, squeeze = self._obs_to_batch_tensor(obs)
        if s_t is None:
            return None
        was_training = self.encoder.training
        self.encoder.eval()
        with torch.no_grad():
            z = self.encoder(s_t)
        if was_training:
            self.encoder.train()
        return z.squeeze(0) if squeeze else z

    def predict(
        self,
        z: Any,
        action: Any,
        active_mask: Any = None,
        **kwargs: Any,
    ) -> Any:
        del kwargs
        if not self.ok or z is None:
            return None
        import torch

        z_t, z_sq = self._latent_to_batch_tensor(z)
        a_t, a_sq = self._action_to_batch_tensor(action)
        if z_t is None or a_t is None:
            return None
        if a_t.shape[0] == 1 and z_t.shape[0] > 1:
            a_t = a_t.expand(z_t.shape[0], -1)
        elif z_t.shape[0] != a_t.shape[0]:
            return None

        mask_t = None
        if active_mask is not None:
            if torch.is_tensor(active_mask):
                mask_t = active_mask.to(device=self.device, dtype=torch.float32)
            else:
                mask_t = torch.tensor(active_mask, device=self.device, dtype=torch.float32)
            if mask_t.ndim == 1:
                mask_t = mask_t.unsqueeze(0).expand(z_t.shape[0], -1)

        was_training = self.predictor.training
        self.predictor.eval()
        with torch.no_grad():
            z_hat = self.predictor(z_t, a_t, active_mask=mask_t)
        if was_training:
            self.predictor.train()
        return z_hat.squeeze(0) if (z_sq and a_sq) else z_hat

    def filter_step(
        self,
        prev_belief: Any,
        action: Any,
        obs: Any,
        visible: Any = None,
        active_mask: Any = None,
    ) -> Any:
        """One occlusion-aware latent belief step.

        When ``visible[i] == 0`` (slot occluded behind an obstacle), the prior
        prediction ``P_slot(prev_belief, action)[i]`` is carried forward strictly
        without overwriting it with ``E_slot(0)``.
        """
        if not self.ok:
            return None
        import torch

        s_obs_t, vis_t, obs_sq = self._obs_to_batch_tensor(obs, visible=visible)
        if s_obs_t is None:
            return None

        enc_was = self.encoder.training
        pred_was = self.predictor.training
        bel_was = self.belief_updater.training
        self.encoder.eval()
        self.predictor.eval()
        self.belief_updater.eval()

        with torch.no_grad():
            z_obs = self.encoder(s_obs_t)
            if prev_belief is None:
                z_post = z_obs
                squeeze = obs_sq
            else:
                z_prev, z_sq = self._latent_to_batch_tensor(prev_belief)
                a_t, _ = self._action_to_batch_tensor(action)
                if z_prev is None or a_t is None or z_prev.shape[1] != z_obs.shape[1]:
                    z_post = None
                    squeeze = False
                else:
                    if a_t.shape[0] == 1 and z_prev.shape[0] > 1:
                        a_t = a_t.expand(z_prev.shape[0], -1)
                    mask_t = None
                    if active_mask is not None:
                        mask_t = (
                            active_mask.to(device=self.device, dtype=torch.float32)
                            if torch.is_tensor(active_mask)
                            else torch.tensor(active_mask, device=self.device, dtype=torch.float32)
                        )
                        if mask_t.ndim == 1:
                            mask_t = mask_t.unsqueeze(0).expand(z_prev.shape[0], -1)
                    z_pred = self.predictor(z_prev, a_t, active_mask=mask_t)
                    z_post = self.belief_updater(z_pred, z_obs, vis_t)
                    squeeze = z_sq and obs_sq

        if enc_was:
            self.encoder.train()
        if pred_was:
            self.predictor.train()
        if bel_was:
            self.belief_updater.train()

        if z_post is None:
            return None
        return z_post.squeeze(0) if squeeze else z_post

    def predict_with_memory(
        self,
        obs_seq: Sequence[Any],
        action_seq: Sequence[Any],
        visible_seq: Optional[Sequence[Any]] = None,
        return_priors: bool = False,
    ) -> Any:
        """Roll out occlusion-aware latent beliefs across a sequence.

        Returns a list of posterior belief tensors ``[b_0, ..., b_{T-1}]`` (each
        ``[N, slot_dim]``). When ``return_priors=True``, returns
        ``(beliefs, priors)`` where ``priors[t]`` is the open-loop prediction for
        step ``t`` computed BEFORE observing ``obs_seq[t]``.
        """
        if not self.ok or not obs_seq:
            return ([], []) if return_priors else []

        beliefs: List[Any] = []
        priors: List[Any] = []

        v0 = visible_seq[0] if visible_seq is not None else None
        b = self.filter_step(None, None, obs_seq[0], visible=v0)
        if b is None:
            return ([], []) if return_priors else []
        beliefs.append(b)
        priors.append(b)

        for t in range(1, len(obs_seq)):
            if t - 1 >= len(action_seq):
                break
            act = action_seq[t - 1]
            prior_t = self.predict(b, act)
            if prior_t is None:
                break
            priors.append(prior_t)
            vt = visible_seq[t] if visible_seq is not None else None
            b = self.filter_step(b, act, obs_seq[t], visible=vt)
            if b is None:
                break
            beliefs.append(b)

        if len(action_seq) >= len(obs_seq) and b is not None:
            extra_prior = self.predict(b, action_seq[len(obs_seq) - 1])
            if extra_prior is not None:
                priors.append(extra_prior)

        return (beliefs, priors) if return_priors else beliefs

    def _sigreg(self, z: Any) -> Any:
        import torch

        if z.shape[0] < 2:
            return z.new_zeros(())
        # Exact Epps-Pulley characteristic-function match against isotropic N(0, I).
        # Deliberately avoids dividing by batch std so low-variance slow-feature
        # collapse onto static slot attributes (e.g. role_id) is strictly penalized.
        proj = z @ self._sig_dirs  # [M, sig_m]
        angles = proj.unsqueeze(-1) * self._sig_t.view(1, 1, -1)
        cos_mean = angles.cos().mean(dim=0)
        sin_mean = angles.sin().mean(dim=0)
        target_cf = torch.exp(-0.5 * (self._sig_t ** 2)).view(1, -1)
        return ((cos_mean - target_cf) ** 2 + sin_mean ** 2).mean()

    def surprise(
        self,
        obs: Any,
        action: Any,
        next_obs: Any,
        *args: Any,
        visible: Any = None,
        next_visible: Any = None,
        **kwargs: Any,
    ) -> Optional[float]:
        del args, kwargs
        if not self.ok:
            return None
        import torch

        o_t, v0_t, _ = self._obs_to_batch_tensor(obs, visible=visible)
        a_t, _ = self._action_to_batch_tensor(action)
        no_t, v1_t, _ = self._obs_to_batch_tensor(next_obs, visible=next_visible)
        if o_t is None or a_t is None or no_t is None or o_t.shape[1] != no_t.shape[1]:
            return None

        with torch.no_grad():
            self.encoder.eval()
            self.predictor.eval()
            z0 = self.encoder(o_t)
            z1 = self.encoder(no_t)
            z_hat = self.predictor(z0, a_t)
            mask = (v0_t * v1_t).unsqueeze(-1)
            denom = (mask.sum() * self.slot_dim).clamp(min=1.0)
            err = float((((z_hat - z1) ** 2) * mask).sum().item() / denom.item())
        return err

    def _collate_transitions(
        self,
        batch: List[
            Tuple[List[List[float]], List[float], List[float], List[List[float]], List[float]]
        ],
    ) -> Tuple[Any, Any, Any, Any, Any, Any]:
        import torch

        max_n = max(len(b[0]) for b in batch)
        zero_slot = [0.0] * self.slot_obs_dim
        s0_l: List[List[List[float]]] = []
        v0_l: List[List[float]] = []
        act_l: List[List[float]] = []
        s1_l: List[List[List[float]]] = []
        v1_l: List[List[float]] = []
        act_m_l: List[List[float]] = []

        for o0, m0, a, o1, m1 in batch:
            n = len(o0)
            pad = max_n - n
            if pad:
                s0_l.append(o0 + [zero_slot] * pad)
                v0_l.append(m0 + [0.0] * pad)
                s1_l.append(o1 + [zero_slot] * pad)
                v1_l.append(m1 + [0.0] * pad)
                act_m_l.append([1.0] * n + [0.0] * pad)
            else:
                s0_l.append(o0)
                v0_l.append(m0)
                s1_l.append(o1)
                v1_l.append(m1)
                act_m_l.append([1.0] * n)
            act_l.append(a)

        s0 = torch.tensor(s0_l, device=self.device, dtype=torch.float32)
        v0 = torch.tensor(v0_l, device=self.device, dtype=torch.float32)
        act = torch.tensor(act_l, device=self.device, dtype=torch.float32)
        s1 = torch.tensor(s1_l, device=self.device, dtype=torch.float32)
        v1 = torch.tensor(v1_l, device=self.device, dtype=torch.float32)
        active = torch.tensor(act_m_l, device=self.device, dtype=torch.float32)
        return s0, v0, act, s1, v1, active

    def _apply_cjepa_slot_mask(self, z0: Any, active_mask: Any) -> Tuple[Any, Any]:
        """Mask a strict random subset of active slots with ``slot_mask_token``.

        Returns ``(z0_masked, masked_bool)`` without mutating ``z0`` (identity anchor).
        """
        import torch

        B, N, _ = z0.shape
        if N < 2 or self.object_mask_prob <= 0.0:
            return z0.clone(), torch.zeros((B, N), device=z0.device, dtype=torch.bool)

        act_bool = active_mask > 0.5
        act_count = act_bool.sum(dim=1)  # [B]
        rand = torch.rand((B, N), device=z0.device)
        masked = (rand < self.object_mask_prob) & act_bool

        # Ensure strict subset (1 <= count < active_count) for every item with >= 2 active slots
        m_count = masked.sum(dim=1)
        need_one = (act_count >= 2) & (m_count == 0)
        if need_one.any():
            # Pick highest-random active slot
            pick = (rand * act_bool.float() - (~act_bool).float()).argmax(dim=1)
            idx_b = need_one.nonzero(as_tuple=False).squeeze(-1)
            masked[idx_b, pick[idx_b]] = True

        all_masked = (act_count >= 2) & (masked.sum(dim=1) >= act_count)
        if all_masked.any():
            # Unmask lowest-random active slot
            unpick = (rand + (~act_bool).float() * 2.0).argmin(dim=1)
            idx_b = all_masked.nonzero(as_tuple=False).squeeze(-1)
            masked[idx_b, unpick[idx_b]] = False

        tok = self.predictor.slot_mask_token.expand(B, N, -1)
        z0_masked = torch.where(masked.unsqueeze(-1), tok, z0)
        return z0_masked, masked

    def _rollout_occlusion_loss(self, rollout_bs: int) -> Any:
        import torch

        eligible = [ep for ep in self._episodes if len(ep[2]) >= 2]
        if self._cur_ep_act and len(self._cur_ep_act) >= 2:
            eligible.append((self._cur_ep_obs, self._cur_ep_vis, self._cur_ep_act))
        if not eligible or self.rollout_steps < 2:
            return torch.zeros((), device=self.device, dtype=torch.float32)

        L = max(2, int(self.rollout_steps))
        long_enough = [ep for ep in eligible if len(ep[2]) >= L]
        if not long_enough:
            L = min(L, max(len(ep[2]) for ep in eligible))
            long_enough = [ep for ep in eligible if len(ep[2]) >= L]

        windows = []
        for _ in range(rollout_bs):
            ep_obs, ep_vis, ep_act = self._rng.choice(long_enough)
            start = self._rng.randint(0, len(ep_act) - L)
            windows.append(
                (
                    ep_obs[start : start + L + 1],
                    ep_vis[start : start + L + 1],
                    ep_act[start : start + L],
                )
            )

        B = len(windows)
        max_n = max(len(w[0][0]) for w in windows)
        zero_slot = [0.0] * self.slot_obs_dim

        obs_l = []
        vis_l = []
        act_l = []
        act_m_l = []
        for w_obs, w_vis, w_act in windows:
            n = len(w_obs[0])
            pad = max_n - n
            if pad:
                obs_l.append([frame + [zero_slot] * pad for frame in w_obs])
                vis_l.append([v + [0.0] * pad for v in w_vis])
                act_m_l.append([1.0] * n + [0.0] * pad)
            else:
                obs_l.append(w_obs)
                vis_l.append(w_vis)
                act_m_l.append([1.0] * n)
            act_l.append(w_act)

        obs_t = torch.tensor(obs_l, device=self.device, dtype=torch.float32)  # [B, L+1, N, D]
        vis_t = torch.tensor(vis_l, device=self.device, dtype=torch.float32)  # [B, L+1, N]
        act_t = torch.tensor(act_l, device=self.device, dtype=torch.float32)  # [B, L, A]
        active = torch.tensor(act_m_l, device=self.device, dtype=torch.float32)  # [B, N]

        # Synthetic multi-step occlusion mask: hide 1 active slot for steps 1..L-1
        synth_vis = vis_t.clone()
        for b in range(B):
            n = len(windows[b][0][0])
            if n > 0:
                occl_slot = self._rng.randrange(n)
                synth_vis[b, 1:L, occl_slot] = 0.0

        # Encode all ground-truth frames in one batched pass (detached targets for rollout)
        with torch.no_grad():
            z_all_true = self.encoder(obs_t.reshape(B * (L + 1), max_n, self.slot_obs_dim)).view(
                B, L + 1, max_n, self.slot_dim
            )
            z_zero = self.encoder(torch.zeros((1, 1, self.slot_obs_dim), device=self.device))

        z_belief = self.encoder(obs_t[:, 0])
        total_err = torch.zeros((), device=self.device)
        total_w = torch.zeros((), device=self.device)

        for k in range(1, L + 1):
            z_pred = self.predictor(z_belief, act_t[:, k - 1], active_mask=active)
            sup_mask = (vis_t[:, k] * active * vis_t[:, 0]).unsqueeze(-1)
            total_err = total_err + (((z_pred - z_all_true[:, k]) ** 2) * sup_mask).sum()
            total_w = total_w + sup_mask.sum() * self.slot_dim

            if k < L:
                vis_k = synth_vis[:, k].unsqueeze(-1) > 0.5
                z_obs_k = torch.where(vis_k, z_all_true[:, k], z_zero.expand(B, max_n, -1))
                z_belief = self.belief_updater(z_pred, z_obs_k, synth_vis[:, k] * active)

        return total_err / total_w.clamp(min=1.0)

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

        bs = min(int(batch_size or self.batch_size), len(self._buf))
        if bs < 2:
            return None

        self.encoder.train()
        self.predictor.train()
        self.belief_updater.train()

        buf_list = list(self._buf)
        params = (
            list(self.encoder.parameters())
            + list(self.predictor.parameters())
            + list(self.belief_updater.parameters())
        )

        last_loss = 0.0
        last_mse = 0.0
        last_sig = 0.0
        last_mask_mse = 0.0
        last_rollout_mse = 0.0
        last_sparsity = 0.0

        for _ in range(max(1, int(steps))):
            batch = self._rng.sample(buf_list, bs) if bs < len(buf_list) else buf_list
            s0, v0, act, s1, v1, active = self._collate_transitions(batch)

            vis0_idx = (v0 * active) > 0.5
            vis1_idx = (v1 * active) > 0.5
            if int(self.encoder.obs_updates.item()) < 40:
                vis_obs = torch.cat([s0[vis0_idx], s1[vis1_idx]], dim=0)
                self.encoder.update_stats(vis_obs)

            z0 = self.encoder(s0)
            z1 = self.encoder(s1)
            z_hat, gates, a_gate = self.predictor(
                z0, act, active_mask=active, return_gates=True
            )

            vis_both = (v0 * v1 * active).unsqueeze(-1)
            denom = (vis_both.sum() * self.slot_dim).clamp(min=1.0)
            mse = (((z_hat - z1) ** 2) * vis_both).sum() / denom

            # Epps-Pulley SIGReg across active visible slot latents (pooled + per-slot)
            active_latents = torch.cat([z0[vis0_idx], z1[vis1_idx]], dim=0)
            sig = self._sigreg(active_latents)
            if z0.shape[1] >= 2:
                slot_sigs = []
                for s_idx in range(z0.shape[1]):
                    m0 = vis0_idx[:, s_idx]
                    m1 = vis1_idx[:, s_idx]
                    if int(m0.sum().item()) + int(m1.sum().item()) >= 8:
                        slot_sigs.append(
                            self._sigreg(torch.cat([z0[m0, s_idx], z1[m1, s_idx]], dim=0))
                        )
                if slot_sigs:
                    sig = 0.5 * sig + 0.5 * (sum(slot_sigs) / float(len(slot_sigs)))

            # C-JEPA object-level masking (leaves z0 intact as identity anchor)
            if self.object_mask_prob > 0.0 and z0.shape[1] >= 2:
                z0_masked, masked_bool = self._apply_cjepa_slot_mask(z0, active)
                z_hat_masked = self.predictor(z0_masked, act, active_mask=active)
                unmasked_w = ((~masked_bool).float() * v0 * v1 * active).unsqueeze(-1)
                masked_w = (masked_bool.float() * v0 * v1 * active).unsqueeze(-1) * 0.1
                comb_w = unmasked_w + masked_w
                mask_mse = (((z_hat_masked - z1.detach()) ** 2) * comb_w).sum() / (
                    comb_w.sum() * self.slot_dim
                ).clamp(min=1.0)
            else:
                mask_mse = z0.new_zeros(())

            # Multi-step occluded rollout supervision (trains predictor + belief gate)
            if self.rollout_weight > 0.0 and self.rollout_steps >= 2:
                rollout_mse = self._rollout_occlusion_loss(min(24, bs))
            else:
                rollout_mse = z0.new_zeros(())

            # Sparse pairwise interaction & action-gate regularization
            active_f = active.sum().clamp(min=1.0)
            act_reg = (a_gate.squeeze(-1) * active).sum() / active_f
            gate_reg = gates.mean()
            sparsity = gate_reg + act_reg

            loss = (
                mse
                + self.sig_lambda * sig
                + 0.25 * mask_mse
                + self.rollout_weight * rollout_mse
                + self.sparsity_lambda * sparsity
            )

            self._opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            self._opt.step()
            self.step += 1

            last_loss = float(loss.item())
            last_mse = float(mse.item())
            last_sig = float(sig.item())
            last_mask_mse = float(mask_mse.item())
            last_rollout_mse = float(rollout_mse.item())
            last_sparsity = float(sparsity.item())

        return {
            "loss": last_loss,
            "mse": last_mse,
            "sigreg": last_sig,
            "mask_mse": last_mask_mse,
            "rollout_mse": last_rollout_mse,
            "sparsity": last_sparsity,
            "step": self.step,
        }

    def infer_target_slots(
        self,
        z0: Any,
        zg: Any,
        horizon: int = 6,
        n_probe: int = 48,
        action_low: Optional[float] = None,
        action_high: Optional[float] = None,
    ) -> List[int]:
        """Identify controllable, goal-relevant slots and filter out distractors."""
        import torch

        lo = self.action_low if action_low is None else float(action_low)
        hi = self.action_high if action_high is None else float(action_high)
        N_slots = z0.shape[0]
        if N_slots <= 1:
            return [0]

        H = max(1, int(horizon))
        P = max(8, int(n_probe))
        self.predictor.eval()
        with torch.no_grad():
            z_cur = z0.unsqueeze(0).expand(P, -1, -1)
            acts = torch.empty((P, H, self.action_dim), device=self.device).uniform_(lo, hi)
            # Include a zero-action reference trajectory at index 0
            acts[0].zero_()
            for h_idx in range(H):
                z_cur = self.predictor(z_cur, acts[:, h_idx, :])
            # Controllability: max latent deviation from zero-action rollout per slot
            ctrl = (z_cur[1:] - z_cur[0:1]).norm(dim=-1).max(dim=0).values  # [N_slots]
            gdiff = (z0 - zg).norm(dim=-1)  # [N_slots]

        max_ctrl = float(ctrl.max().item())
        if max_ctrl > 1e-3:
            thresh = max(1e-3, 0.15 * max_ctrl)
            chosen = [i for i in range(N_slots) if float(ctrl[i].item()) >= thresh]
            if chosen:
                return chosen

        # Fallback: slots that differ most between current state and goal
        max_diff = float(gdiff.max().item())
        if max_diff > 1e-4:
            return [i for i in range(N_slots) if float(gdiff[i].item()) >= 0.25 * max_diff]
        return list(range(N_slots))

    def plan(
        self,
        obs: Any,
        goal: Any = None,
        target_slots: Optional[Sequence[int]] = None,
        horizon: Optional[int] = None,
        iters: Optional[int] = None,
        samples: Optional[int] = None,
        elites: Optional[int] = None,
        action_low: Optional[float] = None,
        action_high: Optional[float] = None,
        belief: Any = None,
        **kwargs: Any,
    ) -> List[List[float]]:
        """Slot-focused goal-conditioned Gaussian CEM planner."""
        del kwargs
        if not self.ok or goal is None:
            return []
        import torch

        if belief is not None:
            z0_b, _ = self._latent_to_batch_tensor(belief)
            if z0_b is None:
                return []
            z0 = z0_b[0]
        else:
            z0 = self.encode(obs)
            if z0 is None:
                return []

        goal_s_t, goal_vis_t, _ = self._obs_to_batch_tensor(goal)
        if goal_s_t is None:
            return []
        self.encoder.eval()
        with torch.no_grad():
            zg = self.encoder(goal_s_t)[0]
        goal_vis = goal_vis_t[0]

        N_slots = z0.shape[0]
        N_goal = zg.shape[0]
        if N_goal < N_slots:
            pad = torch.zeros((N_slots - N_goal, self.slot_dim), device=self.device)
            zg = torch.cat([zg, pad], dim=0)
            goal_vis = torch.cat(
                [goal_vis, torch.zeros(N_slots - N_goal, device=self.device)], dim=0
            )
        elif N_goal > N_slots:
            zg = zg[:N_slots]
            goal_vis = goal_vis[:N_slots]

        H = max(1, int(horizon or self.cem_horizon))
        n_iters = max(1, int(iters or self.cem_iters))
        N_samp = max(8, int(samples or self.cem_samples))
        K = max(2, min(N_samp, int(elites or self.cem_elites)))
        lo = self.action_low if action_low is None else float(action_low)
        hi = self.action_high if action_high is None else float(action_high)

        weights = torch.zeros(N_slots, device=self.device, dtype=torch.float32)
        auto_infer = False
        if target_slots is not None:
            valid = [int(i) for i in target_slots if 0 <= int(i) < N_slots]
            if not valid:
                return []
            for idx in valid:
                weights[idx] = 1.0
        elif float(goal_vis.sum().item()) < float(N_slots) - 0.5 and float(goal_vis.sum().item()) > 0.5:
            weights = goal_vis.clone()
        elif N_slots == 1:
            weights[0] = 1.0
        else:
            auto_infer = True
            weights.fill_(1.0)

        w_norm = weights / weights.sum().clamp(min=1e-6)

        mean = torch.zeros(H, self.action_dim, device=self.device, dtype=torch.float32)
        std = torch.full(
            (H, self.action_dim),
            max(1e-3, (hi - lo) * 0.5),
            device=self.device,
            dtype=torch.float32,
        )
        z_goal_b = zg.unsqueeze(0).expand(N_samp, -1, -1)

        self.predictor.eval()
        with torch.no_grad():
            for it_idx in range(n_iters):
                noise = torch.randn(N_samp, H, self.action_dim, device=self.device)
                cand = (mean.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(lo, hi)
                if auto_infer and it_idx == 0:
                    cand[0].zero_()
                z_cur = z0.unsqueeze(0).expand(N_samp, -1, -1)
                step_err_slot = torch.zeros((N_samp, N_slots), device=self.device)
                for h_idx in range(H):
                    z_cur = self.predictor(z_cur, cand[:, h_idx, :])
                    step_err_slot = step_err_slot + ((z_cur - z_goal_b) ** 2).mean(dim=-1)

                if auto_infer and it_idx == 0:
                    ctrl = (z_cur[1:] - z_cur[0:1]).norm(dim=-1).max(dim=0).values
                    max_ctrl = float(ctrl.max().item())
                    weights.zero_()
                    if max_ctrl > 1e-3:
                        thresh = max(1e-3, 0.15 * max_ctrl)
                        for idx in range(N_slots):
                            if float(ctrl[idx].item()) >= thresh:
                                weights[idx] = 1.0
                    if float(weights.sum().item()) < 0.5:
                        gdiff = (z0 - zg).norm(dim=-1)
                        max_diff = float(gdiff.max().item())
                        if max_diff > 1e-4:
                            for idx in range(N_slots):
                                if float(gdiff[idx].item()) >= 0.25 * max_diff:
                                    weights[idx] = 1.0
                        else:
                            weights.fill_(1.0)
                    w_norm = weights / weights.sum().clamp(min=1e-6)

                final_slot = ((z_cur - z_goal_b) ** 2).mean(dim=-1)
                final_err = (final_slot * w_norm.unsqueeze(0)).sum(dim=-1)
                step_err = (step_err_slot * w_norm.unsqueeze(0)).sum(dim=-1) / float(H)
                scores = -(0.85 * final_err + 0.15 * step_err)
                top_idx = torch.topk(scores, K).indices
                elite = cand[top_idx]
                mean = elite.mean(dim=0)
                std = elite.std(dim=0, unbiased=False).clamp(min=1e-3)

        return [[float(v) for v in row] for row in mean.clamp(lo, hi).cpu().tolist()]

    def decode_obs(self, z: Any) -> Optional[List[float]]:
        """Optional hook distinct from ``decode`` for visualizers."""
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
                    "slot_obs_dim": self.slot_obs_dim,
                    "action_dim": self.action_dim,
                    "slot_dim": self.slot_dim,
                    "hidden_dim": self.hidden_dim,
                    "num_heads": self.num_heads,
                    "max_slots": self.max_slots,
                    "sig_lambda": self.sig_lambda,
                    "sig_m": self.sig_m,
                    "sig_t": self.sig_t,
                    "object_mask_prob": self.object_mask_prob,
                    "rollout_steps": self.rollout_steps,
                    "rollout_weight": self.rollout_weight,
                    "sparsity_lambda": self.sparsity_lambda,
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
                "belief_updater": {
                    k: v.detach().cpu() for k, v in self.belief_updater.state_dict().items()
                },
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
                int(cfg.get("slot_obs_dim", self.slot_obs_dim)) != self.slot_obs_dim
                or int(cfg.get("action_dim", self.action_dim)) != self.action_dim
                or int(cfg.get("slot_dim", self.slot_dim)) != self.slot_dim
                or int(cfg.get("hidden_dim", self.hidden_dim)) != self.hidden_dim
                or int(cfg.get("num_heads", self.num_heads)) != self.num_heads
            ):
                return False
            self.encoder.load_state_dict(payload["encoder"])
            self.predictor.load_state_dict(payload["predictor"])
            if "belief_updater" in payload:
                self.belief_updater.load_state_dict(payload["belief_updater"])
            if "sig_dirs" in payload:
                self._sig_dirs = payload["sig_dirs"].to(self.device)
            if "sig_t" in payload:
                self._sig_t = payload["sig_t"].to(self.device)
            self.step = int(payload.get("step", 0))
            return True
        except Exception:
            return False
