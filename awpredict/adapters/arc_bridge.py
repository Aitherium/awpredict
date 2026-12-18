"""ARC-AGI-3 contract bridge for ``awpredict``.

Bridges serialized ARC-AGI-3 grid strings, offline ``.recording.jsonl``
trajectories, live ``arc_agi`` offline environments (lazy-imported), and
local/remote ``LeWorldModel`` endpoints into ``awpredict.contracts``
(``EnvironmentAdapter`` and ``WorldModel``).

Heavy runtime dependencies (``numpy``, ``torch``, ``httpx``, ``arc_agi``)
are imported lazily inside methods so importing this module stays lightweight
and dependency-free.
"""

from __future__ import annotations

import importlib.util
import inspect
import ipaddress
import json
import logging
import os
import ssl
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse


def parse_arc_grid(obs: Any) -> Optional[List[List[int]]]:
    """Normalize an ARC observation into a 2D ``List[List[int]]`` or ``None``.

    Supports:
      * 2D or 3D nested sequences (3D takes the latest frame ``obs[-1]``)
      * Objects with ``.tolist()`` (e.g. ``numpy.ndarray``, ``torch.Tensor``)
      * Dict payloads containing ``"frame"`` or ``"grid"``
      * JSON-encoded 2D/3D grid strings
      * ``"|"`` or newline-delimited row strings (either per-character hex/digit
        cells or comma/whitespace-separated integers)
    """
    if obs is None:
        return None
    if isinstance(obs, dict):
        if obs.get("frame") is not None:
            return parse_arc_grid(obs["frame"])
        if obs.get("grid") is not None:
            return parse_arc_grid(obs["grid"])
        return None
    if isinstance(obs, str):
        s = obs.strip()
        if not s or s in ("<none>", "<grid>"):
            return None
        if s.startswith("[") or s.startswith("{"):
            try:
                return parse_arc_grid(json.loads(s))
            except (ValueError, TypeError) as exc:
                logging.getLogger(__name__).debug("ARC grid JSON parse skipped: %s", exc)
        rows_raw = s.split("|") if "|" in s else s.splitlines()
        rows: List[List[int]] = []
        for row_s in rows_raw:
            row_s = row_s.strip()
            if not row_s:
                continue
            if "," in row_s or " " in row_s or "\t" in row_s:
                tokens = [t for t in row_s.replace(",", " ").split() if t]
                try:
                    rows.append([
                        int(t, 16) if any(c in "abcdefABCDEF" for c in t) else int(t)
                        for t in tokens
                    ])
                except ValueError:
                    return None
            else:
                row_vals: List[int] = []
                for ch in row_s:
                    if ch in "0123456789abcdefABCDEF":
                        row_vals.append(int(ch, 16))
                    else:
                        return None
                rows.append(row_vals)
        return rows if rows else None
    if hasattr(obs, "tolist") and callable(obs.tolist):
        obs = obs.tolist()
    if isinstance(obs, (list, tuple)):
        if not obs:
            return None
        while (
            isinstance(obs, (list, tuple))
            and obs
            and isinstance(obs[0], (list, tuple))
            and obs[0]
            and isinstance(obs[0][0], (list, tuple))
        ):
            obs = obs[-1]
        if not isinstance(obs, (list, tuple)) or not obs:
            return None
        if not isinstance(obs[0], (list, tuple)):
            return None
        out: List[List[int]] = []
        try:
            for row in obs:
                if not isinstance(row, (list, tuple)):
                    return None
                out.append([int(v) for v in row])
        except (TypeError, ValueError):
            return None
        return out if out else None
    return None


def format_arc_action(action: Any) -> Any:
    """Normalize an ARC action into canonical ``ACTIONk`` / ``ACTION6(x,y)`` form."""
    if isinstance(action, bool):
        return action
    if isinstance(action, int):
        if action == 0:
            return "RESET"
        if 1 <= action <= 7:
            return f"ACTION{action}"
        return action
    if isinstance(action, str):
        s = action.strip()
        if not s:
            return s
        up = s.upper()
        if up == "RESET":
            return "RESET"
        if s.isdigit():
            val = int(s)
            return "RESET" if val == 0 else (f"ACTION{val}" if 1 <= val <= 7 else s)
        if up.startswith("ACTION"):
            return up if "(" in up else up
        return s
    if isinstance(action, (tuple, list)) and len(action) >= 1:
        head = action[0]
        if isinstance(head, str) and head.upper().startswith("ACTION"):
            aid_s = head.upper()
        elif isinstance(head, int):
            aid_s = f"ACTION{head}"
        else:
            return action
        if len(action) >= 3 and aid_s == "ACTION6":
            return f"ACTION6({int(action[1])},{int(action[2])})"
        return aid_s
    if isinstance(action, dict):
        aid = action.get("id", action.get("action"))
        data = action.get("data") if isinstance(action.get("data"), dict) else {}
        x = action.get("x", data.get("x"))
        y = action.get("y", data.get("y"))
        if aid is None:
            return action
        if isinstance(aid, int) and aid == 0:
            return "RESET"
        aid_str = f"ACTION{int(aid)}" if isinstance(aid, int) else format_arc_action(aid)
        if aid_str == "ACTION6" and x is not None and y is not None:
            return f"ACTION6({int(x)},{int(y)})"
        return aid_str
    return action


def _is_ip_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").strip()
    if not host:
        return False
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _resolve_ca_bundle(
    ca_bundle: Optional[str],
    verify_tls: Optional[bool],
    url: str = "",
) -> Any:
    if url.startswith("http://"):
        return True
    if verify_tls is False:
        return False
    env_verify = os.environ.get("AITHER_TLS_VERIFY", "").strip().lower()
    if env_verify in ("0", "false", "no"):
        return False
    candidates = [
        ca_bundle,
        os.environ.get("AITHER_CA_BUNDLE"),
        str(Path.home() / ".aither" / "aithernet-ca-bundle.pem"),
        "/etc/aither/tls/ca-bundle-with-fleet.pem",
        "/certs/ca-chain.pem",
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return ssl.create_default_context(cafile=cand)
    return True if verify_tls is None else bool(verify_tls)


class ArcObsAdapter:
    """``ObsAdapter`` implementation for ARC-AGI-3 grids (16 colors)."""

    name: str = "arc"
    n_categories: int = 16

    def __init__(self) -> None:
        self.ok: bool = importlib.util.find_spec("numpy") is not None

    def token_grid(self, obs: Any) -> Any:
        if importlib.util.find_spec("numpy") is None:
            self.ok = False
            return None
        grid = parse_arc_grid(obs)
        if grid is None:
            return None
        import numpy as np

        try:
            arr = np.asarray(grid, dtype=np.int64)
        except (TypeError, ValueError):
            return None
        if arr.ndim != 2 or arr.size == 0:
            return None
        return np.clip(arr, 0, self.n_categories - 1)

    def cond(self, obs: Any) -> Optional[Any]:
        del obs
        return None


class ArcEnvBridge:
    """Wrap an ARC-style adapter so ``observe`` and ``step`` emit 2D int grids."""

    def __init__(self, adapter: Any) -> None:
        self._adapter = adapter
        self.domain: str = str(getattr(adapter, "domain", "arc"))

    def observe(self, env_state: Any = None) -> Optional[List[List[int]]]:
        if env_state is None and callable(getattr(self._adapter, "raw_grid", None)):
            raw = self._adapter.raw_grid()
            if raw is not None:
                parsed = parse_arc_grid(raw)
                if parsed is not None:
                    return parsed
        obs = (
            self._adapter.observe()
            if env_state is None
            else self._adapter.observe(env_state)
        )
        return parse_arc_grid(obs)

    def actions(self) -> Sequence[Any]:
        return list(self._adapter.actions())

    def step(self, action: Any) -> Tuple[Any, float, bool, Dict[str, Any]]:
        nxt, reward, done, info = self._adapter.step(action)
        grid: Optional[List[List[int]]] = None
        if callable(getattr(self._adapter, "raw_grid", None)):
            raw = self._adapter.raw_grid()
            if raw is not None:
                grid = parse_arc_grid(raw)
        if grid is None:
            grid = parse_arc_grid(nxt)
        return (
            grid if grid is not None else nxt,
            float(reward),
            bool(done),
            dict(info or {}),
        )

    def close(self) -> None:
        if callable(getattr(self._adapter, "close", None)):
            self._adapter.close()


class ArcRecordingEnv:
    """``EnvironmentAdapter`` over a real ARC-AGI-3 ``.recording.jsonl`` trajectory."""

    def __init__(
        self,
        recording_path: str,
        game_id: Optional[str] = None,
        segment: str = "longest",
    ) -> None:
        self._path = Path(recording_path)
        self._frames: List[Dict[str, Any]] = []
        self._segments: List[List[Dict[str, Any]]] = []
        self._load_recording(segment=segment)
        derived_game = (
            game_id
            or (self._frames[0].get("game_id") if self._frames else None)
            or self._path.name.split(".")[0]
            or "unknown"
        )
        self._game = str(derived_game)
        self.domain: str = f"arc:{self._game}"
        self._idx: int = 0
        self.ok: bool = len(self._frames) > 0

    def _load_recording(self, segment: str = "longest") -> None:
        if not self._path.is_file():
            raise FileNotFoundError(f"ARC recording not found: {self._path}")
        raw_frames: List[Dict[str, Any]] = []
        with open(self._path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                data = obj.get("data")
                if not isinstance(data, dict):
                    continue
                frame = data.get("frame")
                grid = parse_arc_grid(frame)
                if grid is None:
                    continue
                ai = data.get("action_input") or {}
                aid = ai.get("id")
                adata = ai.get("data") or {}
                avail = data.get("available_actions") or [1, 2, 3, 4, 5, 6, 7]
                avail_clean = [int(a) for a in avail if int(a) != 0]
                raw_frames.append(
                    {
                        "game_id": data.get("game_id"),
                        "grid": grid,
                        "state": str(data.get("state") or "NOT_FINISHED"),
                        "levels_completed": int(data.get("levels_completed") or 0),
                        "full_reset": bool(data.get("full_reset")),
                        "action_id": int(aid) if aid is not None else None,
                        "action_x": adata.get("x"),
                        "action_y": adata.get("y"),
                        "available_actions": avail_clean or [1, 2, 3, 4, 5, 6, 7],
                    }
                )
        if not raw_frames:
            return
        segments: List[List[Dict[str, Any]]] = []
        cur: List[Dict[str, Any]] = []
        for fr in raw_frames:
            is_reset = fr["full_reset"] or (fr["action_id"] == 0 and len(cur) > 0)
            if is_reset and cur:
                segments.append(cur)
                cur = [fr]
            else:
                cur.append(fr)
        if cur:
            segments.append(cur)
        self._segments = segments
        if segment == "first":
            self._frames = segments[0]
        elif segment == "last":
            self._frames = segments[-1]
        else:
            self._frames = max(segments, key=len)

    def __len__(self) -> int:
        return len(self._frames)

    def reset(self) -> List[List[int]]:
        self._idx = 0
        if not self._frames:
            return []
        return [list(r) for r in self._frames[0]["grid"]]

    def observe(self, env_state: Any = None) -> Optional[List[List[int]]]:
        if env_state is not None:
            return parse_arc_grid(env_state)
        if not self._frames:
            return None
        return [list(r) for r in self._frames[self._idx]["grid"]]

    def actions(self) -> Sequence[int]:
        if not self._frames:
            return [1, 2, 3, 4, 5, 6, 7]
        return list(self._frames[self._idx]["available_actions"])

    def recorded_action(self, index: Optional[int] = None) -> Any:
        """Return the recorded action taken FROM ``index`` (or ``self._idx``) to ``index + 1``."""
        idx = self._idx if index is None else int(index)
        nxt = idx + 1
        if nxt >= len(self._frames):
            return None
        fr = self._frames[nxt]
        aid = fr["action_id"]
        if aid is None:
            return None
        if aid == 6 and fr["action_x"] is not None and fr["action_y"] is not None:
            return f"ACTION6({int(fr['action_x'])},{int(fr['action_y'])})"
        return format_arc_action(aid)

    def step(self, action: Any) -> Tuple[List[List[int]], float, bool, Dict[str, Any]]:
        if not self._frames:
            raise RuntimeError("ArcRecordingEnv has no frames")
        if self._idx >= len(self._frames) - 1:
            cur = self._frames[-1]
            return (
                [list(r) for r in cur["grid"]],
                0.0,
                True,
                {"state": cur["state"], "t": self._idx, "exhausted": True},
            )
        prev = self._frames[self._idx]
        nxt = self._frames[self._idx + 1]
        self._idx += 1
        rec_action = self.recorded_action(self._idx - 1)
        req_norm = format_arc_action(action)
        level_delta = max(0, nxt["levels_completed"] - prev["levels_completed"])
        reward = float(level_delta) + (1.0 if nxt["state"] == "WIN" else 0.0)
        done = bool(
            nxt["state"] in ("WIN", "GAME_OVER")
            or self._idx >= len(self._frames) - 1
        )
        info = {
            "t": self._idx,
            "state": nxt["state"],
            "levels_completed": nxt["levels_completed"],
            "requested_action": req_norm,
            "recorded_action": rec_action,
            "action_matched": str(req_norm) == str(rec_action),
        }
        return [list(r) for r in nxt["grid"]], reward, done, info


class ArcArcadeEnv:
    """Lazy-imported ``arc_agi`` offline ``EnvironmentAdapter`` (no eager dependency)."""

    def __init__(
        self,
        game_id: str,
        environments_dir: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        self._game = str(game_id)
        self.domain: str = f"arc:{self._game}"
        self._env_dir = environments_dir or os.environ.get("ADK_ARC_ENV_DIR")
        self._seed = int(seed)
        self._arcade: Any = None
        self._env: Any = None
        self._last_frame: Any = None
        self.ok: bool = importlib.util.find_spec("arc_agi") is not None

    def _ensure_env(self) -> None:
        if self._env is not None:
            return
        if importlib.util.find_spec("arc_agi") is None:
            self.ok = False
            raise RuntimeError(
                "arc_agi is not installed; install arc-agi or use ArcRecordingEnv"
            )
        import arc_agi

        kwargs: Dict[str, Any] = {}
        op_mode = getattr(arc_agi, "OperationMode", None)
        if op_mode is not None and hasattr(op_mode, "OFFLINE"):
            kwargs["operation_mode"] = op_mode.OFFLINE
        if self._env_dir:
            kwargs["environments_dir"] = self._env_dir
        self._arcade = arc_agi.Arcade(**kwargs)
        self._env = self._arcade.make(self._game, seed=self._seed)
        self._last_frame = self._env.reset()
        self.ok = True

    def reset(self) -> Optional[List[List[int]]]:
        self._ensure_env()
        self._last_frame = self._env.reset()
        return self.observe()

    def observe(self, env_state: Any = None) -> Optional[List[List[int]]]:
        if env_state is not None:
            return parse_arc_grid(env_state)
        if self._last_frame is None:
            if not self.ok:
                return None
            self._ensure_env()
        frame_obj = getattr(self._last_frame, "frame", self._last_frame)
        return parse_arc_grid(frame_obj)

    def actions(self) -> Sequence[int]:
        if self._last_frame is None:
            return [1, 2, 3, 4, 5, 6, 7]
        avail = getattr(self._last_frame, "available_actions", None) or []
        out = []
        for a in avail:
            val = getattr(a, "value", a)
            if isinstance(val, int) and val != 0:
                out.append(val)
        return out or [1, 2, 3, 4, 5, 6, 7]

    def step(self, action: Any) -> Tuple[Optional[List[List[int]]], float, bool, Dict[str, Any]]:
        self._ensure_env()
        self._last_frame = self._env.step(action)
        grid = self.observe()
        state = str(getattr(self._last_frame, "state", "NOT_FINISHED"))
        reward = 1.0 if "WIN" in state else 0.0
        done = ("WIN" in state) or ("GAME_OVER" in state)
        return grid, reward, done, {"state": state}


class ArcWorldModelBridge:
    """``WorldModel`` wrapper unifying local ``LeWorldModel`` and remote ``:8197``."""

    def __init__(
        self,
        backend: str = "local",
        local_model: Any = None,
        url: Optional[str] = None,
        token: Optional[str] = None,
        ca_bundle: Optional[str] = None,
        sni_hostname: Optional[str] = None,
        verify_tls: Optional[bool] = None,
        timeout_s: float = 10.0,
        grid: int = 64,
        device: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        self.backend = str(backend).strip().lower()
        if self.backend not in ("local", "remote"):
            raise ValueError(f"Unsupported ArcWorldModelBridge backend: {backend!r}")
        self._model: Any = None
        self._url: str = ""
        self._token: str = ""
        self._verify: Any = True
        self._sni_hostname: Optional[str] = None
        self._timeout_s: float = float(timeout_s)
        self._device: Optional[str] = device
        self.ok: bool = False

        if self.backend == "local":
            if local_model is not None:
                self._model = local_model
            else:
                from awpredict.core.lewm import LeWorldModel

                self._model = LeWorldModel(grid=grid, device=device, seed=seed)
            self.ok = bool(getattr(self._model, "ok", False))
        else:
            self._url = (
                url or os.environ.get("AWPREDICT_WM_URL", "https://127.0.0.1:8197")
            ).rstrip("/")
            self._token = (
                token
                or os.environ.get("AWPREDICT_WM_TOKEN")
                or os.environ.get("AITHER_WM_INTERNAL_TOKEN")
                or ""
            ).strip()
            self._verify = _resolve_ca_bundle(ca_bundle, verify_tls, url=self._url)
            sni = sni_hostname or os.environ.get("AWPREDICT_WM_SNI")
            self._sni_hostname = sni.strip() if isinstance(sni, str) and sni.strip() else None
            self.ok = self._probe_remote()

    def _remote_extensions(self) -> Dict[str, Any]:
        if (
            self._url.startswith("https://")
            and self._sni_hostname
            and _is_ip_host(self._url)
        ):
            return {"sni_hostname": self._sni_hostname}
        return {}

    def _remote_request(
        self,
        method: str,
        path: str,
        json_body: Optional[Dict[str, Any]] = None,
        auth: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if importlib.util.find_spec("httpx") is None:
            return None
        import httpx

        headers: Dict[str, str] = {}
        if auth and self._token:
            headers["X-WM-Token"] = self._token
        ext = self._remote_extensions()
        req_kwargs: Dict[str, Any] = {
            "headers": headers,
            "timeout": self._timeout_s,
        }
        if json_body is not None:
            req_kwargs["json"] = json_body
        if ext:
            req_kwargs["extensions"] = ext
        try:
            with httpx.Client(verify=self._verify, timeout=self._timeout_s) as client:
                resp = client.request(method, f"{self._url}{path}", **req_kwargs)
            if resp.status_code != 200:
                return None
            data = resp.json()
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _probe_remote(self) -> bool:
        data = self._remote_request("GET", "/health")
        return bool(data and data.get("ok"))

    def health(self) -> Dict[str, Any]:
        if self.backend == "local":
            return {"ok": self.ok, "backend": "local"}
        return self._remote_request("GET", "/health") or {"ok": False, "backend": "remote"}

    def observe(
        self,
        obs: Any,
        action: Any,
        next_obs: Any,
        *args: Any,
        game: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        g0 = parse_arc_grid(obs)
        g1 = parse_arc_grid(next_obs)
        if g0 is None or g1 is None:
            return "drop:coerce"
        act = format_arc_action(action)
        if self.backend == "local":
            return self._model.observe(g0, act, g1, *args, game=game, **kwargs)
        if not self.ok:
            return "error:remote"
        payload: Dict[str, Any] = {"grid": g0, "action": act, "next_grid": g1}
        if game is not None:
            payload["game"] = game
        data = self._remote_request("POST", "/observe", payload, auth=True)
        if not data:
            return "error:remote"
        return data.get("status", "ok" if data.get("buffered") else "drop")

    def encode(self, obs: Any, cond: Any = None) -> Any:
        g = parse_arc_grid(obs)
        if g is None:
            return None
        if self.backend == "local":
            return self._model.encode(g, cond=cond)
        if not self.ok:
            return None
        data = self._remote_request("POST", "/encode", {"grid": g})
        return data.get("z") if data else None

    def predict(
        self,
        z: Any,
        action: Any,
        ctx: Any = None,
        game: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        if z is None:
            return None
        act = format_arc_action(action)
        if self.backend == "local":
            return self._model.predict(z, act, ctx=ctx, game=game, **kwargs)
        if not self.ok:
            return None
        z_list = z.tolist() if hasattr(z, "tolist") else list(z)
        payload: Dict[str, Any] = {"z": z_list, "action": act}
        if ctx is not None:
            payload["ctx"] = ctx.tolist() if hasattr(ctx, "tolist") else list(ctx)
        data = self._remote_request("POST", "/predict", payload)
        if not data:
            return None
        return data.get("z_hat", data.get("z_next"))

    def surprise(
        self,
        obs: Any,
        action: Any,
        next_obs: Any,
        *args: Any,
        game: Optional[str] = None,
        **kwargs: Any,
    ) -> Optional[float]:
        g0 = parse_arc_grid(obs)
        g1 = parse_arc_grid(next_obs)
        if g0 is None or g1 is None:
            return None
        act = format_arc_action(action)
        if self.backend == "local":
            return self._model.surprise(g0, act, g1, *args, **kwargs)
        if not self.ok:
            return None
        payload: Dict[str, Any] = {"grid": g0, "action": act, "next_grid": g1}
        if game is not None:
            payload["game"] = game
        data = self._remote_request("POST", "/surprise", payload)
        if not data:
            return None
        val = data.get("surprise")
        return float(val) if isinstance(val, (int, float)) else None

    def train_step(self, *args: Any, steps: int = 1, **kwargs: Any) -> Optional[Dict[str, Any]]:
        if self.backend == "local":
            n_steps = max(1, int(steps))
            last_res: Optional[Dict[str, Any]] = None
            for _ in range(n_steps):
                res = self._model.train_step(*args, **kwargs)
                if res is not None:
                    last_res = res
            return last_res
        if not self.ok:
            return None
        data = self._remote_request("POST", "/train", {"steps": int(steps)}, auth=True)
        if not data:
            return None
        res = data.get("result", data)
        return res if isinstance(res, dict) else None

    def plan_curious(
        self,
        obs: Any,
        game: Optional[str] = None,
        horizon: Optional[int] = None,
        iters: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        g0 = parse_arc_grid(obs)
        if g0 is None:
            return {"actions": [], "reward": 0.0, "per_action_reward": []}
        if self.backend == "local":
            return self._model.plan_curious(
                g0, game=game, horizon=horizon, iters=iters, **kwargs
            )
        if not self.ok:
            return {"actions": [], "reward": 0.0, "per_action_reward": []}
        payload: Dict[str, Any] = {
            "grid": g0,
            "horizon": int(horizon or 5),
            "iters": int(iters or 5),
        }
        if game is not None:
            payload["game"] = game
        data = self._remote_request("POST", "/plan_curious", payload)
        return data or {"actions": [], "reward": 0.0, "per_action_reward": []}

    def plan(
        self,
        obs: Any,
        goal_obs: Any = None,
        *args: Any,
        game: Optional[str] = None,
        horizon: Optional[int] = None,
        iters: Optional[int] = None,
        **kwargs: Any,
    ) -> List[str]:
        g0 = parse_arc_grid(obs)
        if g0 is None:
            return []
        if goal_obs is not None:
            g_goal = parse_arc_grid(goal_obs)
            if g_goal is None:
                return []
            if self.backend == "local":
                return list(
                    self._model.plan(g0, g_goal, horizon=horizon, iters=iters)
                )
            if not self.ok:
                return []
            data = self._remote_request(
                "POST",
                "/plan",
                {
                    "grid": g0,
                    "goal_grid": g_goal,
                    "horizon": int(horizon or 5),
                    "iters": int(iters or 8),
                },
            )
            return list((data or {}).get("actions", []))
        res = self.plan_curious(
            g0, game=game, horizon=horizon, iters=iters, **kwargs
        )
        return list(res.get("actions", []))

    def save(self, path: str, *args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        if self.backend == "local":
            return bool(self._model.save(path))
        if not self.ok:
            return False
        data = self._remote_request(
            "POST", "/save", {"path": os.path.basename(path)}, auth=True
        )
        return bool(data and data.get("ok"))

    def load(self, path: str, *args: Any, **kwargs: Any) -> Any:
        del args
        if self.backend == "local":
            if not path or not os.path.isfile(path):
                return False
            dev: Any = kwargs.get("device", self._device)
            if dev is None:
                model_dev = getattr(self._model, "device", None)
                if model_dev is not None:
                    dev = str(model_dev)
            elif not isinstance(dev, str):
                dev = str(dev)
            loader = type(self._model).load
            load_kwargs: Dict[str, Any] = {}
            if dev is not None:
                try:
                    params = inspect.signature(loader).parameters
                    if "device" in params or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in params.values()
                    ):
                        load_kwargs["device"] = dev
                except (TypeError, ValueError):
                    load_kwargs["device"] = dev
            loaded = loader(path, **load_kwargs)
            if loaded is not None and getattr(loaded, "ok", False):
                self._model = loaded
                self.ok = True
                return True
            return False
        return False
