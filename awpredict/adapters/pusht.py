"""Clean-room continuous 2D Push-T physics environment for ``awpredict``.

Implements a pure-``numpy`` continuous rigid-body T-block pushed by a circular
end-effector in ``[0, workspace_size]^2``, conforming to
``awpredict.contracts.EnvironmentAdapter`` (``domain = "pusht"``).

``numpy`` is imported lazily inside methods so module import remains lightweight.
"""

from __future__ import annotations

import importlib.util
import math
import random
from typing import Any, Dict, List, Optional, Tuple


class PushTEnv:
    """Continuous 2D Push-T rigid-body manipulation environment.

    Observation vector (10D floats):
        ``[ax, ay, bx, by, cos(theta), sin(theta), tx, ty, cos(t_theta), sin(t_theta)]``

    Action space:
        ``step(action)`` accepts any continuous 2D displacement/velocity vector
        ``(dx, dy)`` clamped to ``[-action_scale, action_scale]^2``.
        ``actions()`` returns 9 representative discrete 2D velocity vectors for
        contracts or discrete-exploration loops.
    """

    domain: str = "pusht"

    def __init__(
        self,
        max_steps: int = 80,
        dt: float = 0.1,
        action_scale: float = 0.08,
        success_iou: float = 0.90,
        seed: Optional[int] = None,
        workspace_size: float = 1.0,
        iou_grid_size: int = 48,
    ) -> None:
        self.max_steps = int(max_steps)
        self.dt = float(dt)
        self.action_scale = float(action_scale)
        self.success_iou = float(success_iou)
        self.workspace_size = float(workspace_size)
        self.iou_grid_size = int(iou_grid_size)
        self._seed = seed
        self._rng = random.Random(seed)
        self.ok: bool = importlib.util.find_spec("numpy") is not None

        # T-block geometry in local block frame:
        # crossbar: width=0.24, height=0.06 centered at (0, +0.06)
        # stem:     width=0.06, height=0.18 centered at (0, -0.06)
        self._bar_center = (0.0, 0.06)
        self._bar_half = (0.12, 0.03)
        self._stem_center = (0.0, -0.06)
        self._stem_half = (0.03, 0.09)
        self._pusher_radius = 0.03

        self.agent_pos: List[float] = [0.5, 0.25]
        self.block_pos: List[float] = [0.5, 0.5]
        self.block_angle: float = 0.0
        self.target_pos: List[float] = [0.5, 0.5]
        self.target_angle: float = 0.0
        self.t: int = 0
        self._grid_pts: Any = None
        self.reset(seed=seed)

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    def reset(
        self,
        seed: Optional[int] = None,
        agent_pos: Optional[List[float]] = None,
        block_pos: Optional[List[float]] = None,
        block_angle: Optional[float] = None,
        target_pos: Optional[List[float]] = None,
        target_angle: Optional[float] = None,
    ) -> List[float]:
        if seed is not None:
            self._rng = random.Random(seed)
        ws = self.workspace_size
        self.target_pos = (
            [float(target_pos[0]), float(target_pos[1])]
            if target_pos is not None
            else [0.5 * ws, 0.5 * ws]
        )
        self.target_angle = float(target_angle) if target_angle is not None else 0.0
        if block_pos is not None:
            self.block_pos = [float(block_pos[0]), float(block_pos[1])]
        else:
            self.block_pos = [
                ws * (0.38 + 0.24 * self._rng.random()),
                ws * (0.38 + 0.24 * self._rng.random()),
            ]
        self.block_angle = (
            self._wrap_angle(float(block_angle))
            if block_angle is not None
            else self._wrap_angle((self._rng.random() - 0.5) * 0.8)
        )
        if agent_pos is not None:
            self.agent_pos = [float(agent_pos[0]), float(agent_pos[1])]
        else:
            self.agent_pos = [
                max(
                    0.05 * ws,
                    min(0.95 * ws, self.block_pos[0] + (self._rng.random() - 0.5) * 0.16 * ws),
                ),
                max(0.05 * ws, min(0.95 * ws, self.block_pos[1] - 0.22 * ws)),
            ]
        self.t = 0
        return self.observe()

    def observe(self, env_state: Any = None) -> List[float]:
        if isinstance(env_state, dict):
            ap = env_state.get("agent_pos", self.agent_pos)
            bp = env_state.get("block_pos", self.block_pos)
            ba = float(env_state.get("block_angle", self.block_angle))
            tp = env_state.get("target_pos", self.target_pos)
            ta = float(env_state.get("target_angle", self.target_angle))
        elif isinstance(env_state, (list, tuple)) and len(env_state) == 10:
            return [float(x) for x in env_state]
        else:
            ap, bp, ba = self.agent_pos, self.block_pos, self.block_angle
            tp, ta = self.target_pos, self.target_angle
        return [
            float(ap[0]),
            float(ap[1]),
            float(bp[0]),
            float(bp[1]),
            float(math.cos(ba)),
            float(math.sin(ba)),
            float(tp[0]),
            float(tp[1]),
            float(math.cos(ta)),
            float(math.sin(ta)),
        ]

    def actions(self) -> List[List[float]]:
        s = self.action_scale
        d = s * 0.7071067811865476
        return [
            [0.0, 0.0],
            [s, 0.0],
            [-s, 0.0],
            [0.0, s],
            [0.0, -s],
            [d, d],
            [-d, d],
            [d, -d],
            [-d, -d],
        ]

    def _in_t_mask(self, pts: Any, pos: List[float], angle: float) -> Any:
        import numpy as np

        c = math.cos(angle)
        s = math.sin(angle)
        dx = pts[..., 0] - pos[0]
        dy = pts[..., 1] - pos[1]
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        in_bar = (np.abs(lx - self._bar_center[0]) <= self._bar_half[0]) & (
            np.abs(ly - self._bar_center[1]) <= self._bar_half[1]
        )
        in_stem = (np.abs(lx - self._stem_center[0]) <= self._stem_half[0]) & (
            np.abs(ly - self._stem_center[1]) <= self._stem_half[1]
        )
        return in_bar | in_stem

    def compute_iou(self) -> float:
        if importlib.util.find_spec("numpy") is None:
            self.ok = False
            return 0.0
        import numpy as np

        if self._grid_pts is None:
            g = self.iou_grid_size
            coords = np.linspace(0.05 * self.workspace_size, 0.95 * self.workspace_size, g)
            xx, yy = np.meshgrid(coords, coords)
            self._grid_pts = np.stack([xx, yy], axis=-1)
        m_b = self._in_t_mask(self._grid_pts, self.block_pos, self.block_angle)
        m_t = self._in_t_mask(self._grid_pts, self.target_pos, self.target_angle)
        union = int(np.sum(m_b | m_t))
        if union <= 0:
            return 0.0
        inter = int(np.sum(m_b & m_t))
        return float(inter / union)

    def step(self, action: Any) -> Tuple[List[float], float, bool, Dict[str, Any]]:
        if importlib.util.find_spec("numpy") is None:
            self.ok = False
            raise RuntimeError("numpy is required for PushTEnv physics stepping")
        import numpy as np

        arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if arr.size < 2:
            raise ValueError(f"PushTEnv action must have 2 elements, got {arr.size}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("PushTEnv action must be finite (no NaN or Inf)")
        s = self.action_scale
        dx = float(np.clip(arr[0], -s, s))
        dy = float(np.clip(arr[1], -s, s))

        substeps = 8
        sub_dx = dx / substeps
        sub_dy = dy / substeps
        ws = self.workspace_size
        lo_a, hi_a = 0.04 * ws, 0.96 * ws
        lo_b, hi_b = 0.14 * ws, 0.86 * ws

        vel = np.zeros(2, dtype=np.float64)
        ang_vel = 0.0
        had_contact = False
        r_a = self._pusher_radius
        max_sub_disp = max(1e-4, 1.5 * s / substeps)

        boxes = (
            (self._bar_center[0], self._bar_center[1], self._bar_half[0], self._bar_half[1]),
            (self._stem_center[0], self._stem_center[1], self._stem_half[0], self._stem_half[1]),
        )

        for _ in range(substeps):
            self.agent_pos[0] = float(np.clip(self.agent_pos[0] + sub_dx, lo_a, hi_a))
            self.agent_pos[1] = float(np.clip(self.agent_pos[1] + sub_dy, lo_a, hi_a))

            c = math.cos(self.block_angle)
            sn = math.sin(self.block_angle)
            rel_x = self.agent_pos[0] - self.block_pos[0]
            rel_y = self.agent_pos[1] - self.block_pos[1]
            lx = c * rel_x + sn * rel_y
            ly = -sn * rel_x + c * rel_y

            step_dx = 0.0
            step_dy = 0.0
            step_dtheta = 0.0
            for cx, cy, hw, hh in boxes:
                px = lx - cx
                py = ly - cy
                cl_x = float(np.clip(px, -hw, hw))
                cl_y = float(np.clip(py, -hh, hh))
                diff_x = px - cl_x
                diff_y = py - cl_y
                dist = math.hypot(diff_x, diff_y)
                if dist < r_a:
                    had_contact = True
                    if dist > 1e-8:
                        nx_l, ny_l = diff_x / dist, diff_y / dist
                        pen = r_a - dist
                    else:
                        dx_face = hw - abs(px)
                        dy_face = hh - abs(py)
                        if dx_face < dy_face:
                            nx_l = 1.0 if px >= 0 else -1.0
                            ny_l = 0.0
                            pen = r_a + dx_face
                        else:
                            nx_l = 0.0
                            ny_l = 1.0 if py >= 0 else -1.0
                            pen = r_a + dy_face

                    nx_w = c * nx_l - sn * ny_l
                    ny_w = sn * nx_l + c * ny_l
                    push_mag = min(pen * 0.55, max_sub_disp)

                    step_dx -= nx_w * push_mag
                    step_dy -= ny_w * push_mag
                    self.agent_pos[0] = float(
                        np.clip(self.agent_pos[0] + nx_w * pen * 0.45, lo_a, hi_a)
                    )
                    self.agent_pos[1] = float(
                        np.clip(self.agent_pos[1] + ny_w * pen * 0.45, lo_a, hi_a)
                    )

                    r_lx = cl_x + cx
                    r_ly = cl_y + cy
                    tau = r_lx * (-ny_l) - r_ly * (-nx_l)
                    step_dtheta += tau * push_mag * 2.5

            vel[0] = 0.4 * vel[0] + step_dx
            vel[1] = 0.4 * vel[1] + step_dy
            ang_vel = 0.4 * ang_vel + step_dtheta
            self.block_pos[0] = float(np.clip(self.block_pos[0] + vel[0], lo_b, hi_b))
            self.block_pos[1] = float(np.clip(self.block_pos[1] + vel[1], lo_b, hi_b))
            self.block_angle = self._wrap_angle(self.block_angle + ang_vel)

        self.t += 1
        iou = self.compute_iou()
        solved = iou >= self.success_iou
        dist_to_block = math.hypot(
            self.agent_pos[0] - self.block_pos[0],
            self.agent_pos[1] - self.block_pos[1],
        )
        pos_err = math.hypot(
            self.block_pos[0] - self.target_pos[0],
            self.block_pos[1] - self.target_pos[1],
        )
        angle_err = abs(self._wrap_angle(self.block_angle - self.target_angle))
        reward = float(iou - 0.1 * dist_to_block)
        done = bool(solved or (self.t >= self.max_steps))
        return (
            self.observe(),
            reward,
            done,
            {
                "iou": float(iou),
                "solved": bool(solved),
                "contact": bool(had_contact),
                "t": self.t,
                "pos_err": float(pos_err),
                "angle_err": float(angle_err),
            },
        )
