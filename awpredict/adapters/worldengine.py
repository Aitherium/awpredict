"""Live continuous world-engine adapter for ``awpredict``.

Wraps two real simulation transport backends under ``EnvironmentAdapter``
(``domain = "worldengine"``):
  * ``"awwe_http"`` — batched 3-body rigid/capsule physics step endpoint
    (``/v1/plane1/status`` + ``/v1/worldengine/step`` -> 39D state, 6D action)
  * ``"prometheus_http"`` — ECS simulation service API
    (``/health``, ``/engine/create``, ``/engine/{id}/start``,
    ``/engine/{id}/control``, ``/tick``, ``/engine/{id}/state``,
    ``/engine/{id}/delta``, ``/engine/{id}/stop`` -> 10D state, 1D/dict action)

Uses Python stdlib ``urllib``/``ssl`` only (zero heavy dependencies) and fails
loudly via ``WorldEngineUnavailableError`` (or ``ok = False`` when
``strict = False``) rather than silently fabricating transitions.
"""

from __future__ import annotations

import json
import logging
import os
import ssl
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


class WorldEngineUnavailableError(RuntimeError):
    """Raised when no live world-engine backend is reachable."""


class WorldEngineAdapter:
    """``EnvironmentAdapter`` over live continuous physics / ECS simulation APIs."""

    domain: str = "worldengine"

    def __init__(
        self,
        backend: str = "auto",
        base_url: Optional[str] = None,
        dt: float = 1.0 / 60.0,
        action_scale: float = 5.0,
        max_steps: int = 50,
        verify_tls: bool = False,
        timeout_s: float = 5.0,
        strict: bool = True,
        step_mode: str = "control",
    ) -> None:
        self.requested_backend = str(backend).strip().lower()
        if self.requested_backend not in ("auto", "awwe_http", "prometheus_http"):
            raise ValueError(f"Unsupported backend: {backend!r}")
        self.dt = float(dt)
        self.action_scale = float(action_scale)
        self.max_steps = int(max_steps)
        self.verify_tls = bool(verify_tls)
        self.timeout_s = float(timeout_s)
        self.strict = bool(strict)
        self.step_mode = str(step_mode).strip().lower()

        self.backend: Optional[str] = None
        self.base_url: str = ""
        self.ok: bool = False
        self._step_count: int = 0

        # awwe_http state: 3 bodies * 7 pose + 3 bodies * 6 vel = 39D
        self._poses: List[List[List[float]]] = []
        self._vels: List[List[List[float]]] = []

        # prometheus_http state
        self._world_id: Optional[str] = None
        self._prom_state: Dict[str, Any] = {}

        self._connect(explicit_url=base_url)
        if self.ok:
            self.reset()

    def _ssl_context_for(self, url: str) -> Optional[ssl.SSLContext]:
        if not url.startswith("https://"):
            return None
        if not self.verify_tls:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            return ctx
        return ssl.create_default_context()

    def _http_json(
        self,
        method: str,
        url: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        body: Optional[bytes] = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        ctx = self._ssl_context_for(url)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s, context=ctx) as resp:
                raw = resp.read().decode("utf-8", "replace")
            data = json.loads(raw) if raw else {}
            if not isinstance(data, dict):
                raise WorldEngineUnavailableError(
                    f"Expected JSON object from {url}, got {type(data).__name__}"
                )
            return data
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:240]
            raise WorldEngineUnavailableError(
                f"HTTP {exc.code} from {url}: {detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise WorldEngineUnavailableError(
                f"WorldEngine request failed ({url}): {exc}"
            ) from exc

    def _probe_awwe(self, url: str) -> bool:
        data = self._http_json("GET", f"{url}/v1/plane1/status")
        if not data.get("ok"):
            return False
        carts = data.get("cartridges") or {}
        we = carts.get("worldengine") or {}
        return bool(we.get("so_present") and we.get("plan_present"))

    def _probe_prometheus(self, url: str) -> bool:
        data = self._http_json("GET", f"{url}/health")
        return str(data.get("status", "")).lower() in ("healthy", "ok") or bool(data.get("ok"))

    def _connect(self, explicit_url: Optional[str]) -> None:
        awwe_url = (
            explicit_url
            if (explicit_url and self.requested_backend == "awwe_http")
            else os.environ.get("AWPREDICT_AWWE_URL", "http://127.0.0.1:8098")
        ).rstrip("/")
        prom_url = (
            explicit_url
            if (explicit_url and self.requested_backend == "prometheus_http")
            else os.environ.get("AWPREDICT_PROMETHEUS_URL", "https://127.0.0.1:8178")
        ).rstrip("/")

        candidates: List[Tuple[str, str]] = []
        if self.requested_backend == "awwe_http":
            candidates.append(("awwe_http", awwe_url))
        elif self.requested_backend == "prometheus_http":
            candidates.append(("prometheus_http", prom_url))
        else:
            if explicit_url:
                candidates.append(("awwe_http", explicit_url.rstrip("/")))
                candidates.append(("prometheus_http", explicit_url.rstrip("/")))
            else:
                candidates.append(("awwe_http", awwe_url))
                candidates.append(("prometheus_http", prom_url))

        errors: List[str] = []
        for kind, url in candidates:
            try:
                ok = (
                    self._probe_awwe(url)
                    if kind == "awwe_http"
                    else self._probe_prometheus(url)
                )
                if ok:
                    self.backend = kind
                    self.base_url = url
                    self.ok = True
                    return
                errors.append(f"{kind}@{url}: readiness check returned false")
            except WorldEngineUnavailableError as exc:
                errors.append(f"{kind}@{url}: {exc}")

        self.ok = False
        if self.strict:
            raise WorldEngineUnavailableError(
                "No live world-engine backend reachable: " + "; ".join(errors)
            )

    def reset(self) -> List[float]:
        if not self.ok or not self.backend:
            raise WorldEngineUnavailableError("WorldEngineAdapter is not connected")
        self._step_count = 0
        if self.backend == "awwe_http":
            self._poses = [
                [
                    [-0.6, 1.2, 0.0, 0.0, 0.0, 0.0, 1.0],
                    [0.0, 1.2, 0.0, 0.0, 0.0, 0.0, 1.0],
                    [0.6, 1.2, 0.0, 0.0, 0.0, 0.0, 1.0],
                ]
            ]
            self._vels = [[[0.0] * 6 for _ in range(3)]]
            return self.observe()

        # prometheus_http
        self.close()
        created = self._http_json(
            "POST",
            f"{self.base_url}/engine/create",
            {
                "tick_rate": 20,
                "game_minutes_per_tick": 1,
                "enable_grand_strategy": True,
                "enable_procedural": False,
                "auto_demo_world": True,
            },
        )
        self._world_id = str(created.get("world_id") or "")
        if not self._world_id:
            raise WorldEngineUnavailableError("Prometheus /engine/create returned no world_id")
        self._http_json("POST", f"{self.base_url}/engine/{self._world_id}/start", {})
        self._http_json(
            "POST",
            f"{self.base_url}/engine/{self._world_id}/control",
            {"mode": "paused"},
        )
        self._prom_state = self._http_json(
            "GET", f"{self.base_url}/engine/{self._world_id}/state"
        )
        return self.observe()

    def observe(self, env_state: Any = None) -> List[float]:
        if env_state is not None:
            if isinstance(env_state, (list, tuple)):
                return [float(x) for x in env_state]
            if isinstance(env_state, dict):
                return self._extract_prom_obs(env_state)
        if self.backend == "awwe_http":
            if not self._poses:
                return [0.0] * 39
            vec: List[float] = []
            for p in self._poses[0]:
                vec.extend(float(v) for v in p)
            for v in self._vels[0]:
                vec.extend(float(x) for x in v)
            return vec
        return self._extract_prom_obs(self._prom_state)

    @staticmethod
    def _extract_prom_obs(state_resp: Dict[str, Any]) -> List[float]:
        eng = state_resp.get("engine") if isinstance(state_resp.get("engine"), dict) else state_resp
        ecs = eng.get("ecs") or {}
        gl = eng.get("game_loop") or {}
        coord = eng.get("coordinator") or {}
        return [
            float(ecs.get("tick_count", 0) or 0),
            float(ecs.get("entity_count", state_resp.get("entities", 0)) or 0),
            float(ecs.get("system_count", 0) or 0),
            float(ecs.get("last_update_ms", 0.0) or 0.0),
            float(gl.get("total_game_minutes", 0.0) or 0.0),
            float(coord.get("synced_npcs", 0) or 0),
            float(coord.get("synced_locations", 0) or 0),
            float(coord.get("synced_factions", 0) or 0),
            float(coord.get("ticks_processed", 0) or 0),
            float(coord.get("events_processed", 0) or 0),
        ]

    def actions(self) -> List[List[float]]:
        if self.backend == "prometheus_http":
            return [[1.0], [2.0], [3.0]]
        s = self.action_scale
        return [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [s, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-s, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, s, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, s, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, s, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, s, 0.0],
        ]

    @staticmethod
    def _normalize_awwe_action(action: Any) -> List[List[List[float]]]:
        if isinstance(action, (list, tuple)) and len(action) == 1 and isinstance(action[0], list):
            if len(action[0]) == 3 and isinstance(action[0][0], list):
                return [[[float(x) for x in row[:6]] for row in action[0]]]
        if isinstance(action, (list, tuple)) and len(action) == 3 and isinstance(action[0], list):
            return [[[float(x) for x in row[:6]] for row in action]]
        vec = [float(x) for x in action][:6] if isinstance(action, (list, tuple)) else [0.0] * 6
        while len(vec) < 6:
            vec.append(0.0)
        return [[list(vec) for _ in range(3)]]

    def step(self, action: Any) -> Tuple[List[float], float, bool, Dict[str, Any]]:
        if not self.ok or not self.backend:
            raise WorldEngineUnavailableError("WorldEngineAdapter is not connected")
        self._step_count += 1
        if self.backend == "awwe_http":
            act_3d = self._normalize_awwe_action(action)
            resp = self._http_json(
                "POST",
                f"{self.base_url}/v1/worldengine/step",
                {
                    "poses": self._poses,
                    "vels": self._vels,
                    "actions": act_3d,
                    "dt": self.dt,
                },
            )
            self._poses = resp.get("next_poses") or self._poses
            self._vels = resp.get("next_vels") or self._vels
            avg_y = sum(p[1] for p in self._poses[0]) / max(1, len(self._poses[0]))
            ground_contacts = int(resp.get("ground_contacts") or 0)
            reward = float(max(0.0, 1.0 - abs(avg_y - 0.5)) - 0.01 * ground_contacts)
            done = bool(self._step_count >= self.max_steps)
            info = {
                "backend": "awwe_http",
                "t": self._step_count,
                "latency_ms": resp.get("latency_ms"),
                "ground_contacts": ground_contacts,
                "capsule_collisions": resp.get("capsule_collisions"),
                "awzeal": resp.get("awzeal"),
            }
            return self.observe(), reward, done, info

        # prometheus_http
        if not self._world_id:
            self.reset()
        prev_obs = self.observe()
        prev_tick = int(prev_obs[0])
        n_ticks = 1
        if isinstance(action, dict):
            if "minutes" in action:
                n_ticks = max(1, min(5, int(action["minutes"])))
        elif isinstance(action, (list, tuple)) and action:
            n_ticks = max(1, min(5, int(round(abs(float(action[0]))))))
        elif isinstance(action, (int, float)):
            n_ticks = max(1, min(5, int(round(abs(float(action))))))

        if self.step_mode == "tick" and isinstance(action, dict) and "minutes" in action:
            self._http_json(
                "POST",
                f"{self.base_url}/tick",
                {"world_id": self._world_id, "minutes": int(action["minutes"])},
            )
            self._prom_state = self._http_json(
                "GET", f"{self.base_url}/engine/{self._world_id}/state"
            )
        else:
            target_tick = prev_tick
            for _ in range(n_ticks):
                target_tick += 1
                self._http_json(
                    "POST",
                    f"{self.base_url}/engine/{self._world_id}/control",
                    {"mode": "step"},
                )
                deadline = time.monotonic() + 0.5
                while time.monotonic() < deadline:
                    state_resp = self._http_json(
                        "GET", f"{self.base_url}/engine/{self._world_id}/state"
                    )
                    cur_tick = int(self._extract_prom_obs(state_resp)[0])
                    if cur_tick >= target_tick:
                        self._prom_state = state_resp
                        break
                    time.sleep(0.02)
                else:
                    self._prom_state = self._http_json(
                        "GET", f"{self.base_url}/engine/{self._world_id}/state"
                    )

        delta_resp = self._http_json(
            "GET", f"{self.base_url}/engine/{self._world_id}/delta"
        )
        obs = self.observe()
        tick_delta = max(0.0, obs[0] - prev_obs[0])
        minute_delta = max(0.0, obs[4] - prev_obs[4])
        reward = float(tick_delta + 0.1 * minute_delta)
        done = bool(self._step_count >= self.max_steps)
        info = {
            "backend": "prometheus_http",
            "t": self._step_count,
            "world_id": self._world_id,
            "tick": delta_resp.get("tick"),
            "delta_count": len(delta_resp.get("deltas") or {}),
        }
        return obs, reward, done, info

    def close(self) -> None:
        if self.backend == "prometheus_http" and self._world_id:
            try:
                self._http_json(
                    "POST", f"{self.base_url}/engine/{self._world_id}/stop", {}
                )
            except WorldEngineUnavailableError as exc:
                logging.getLogger(__name__).debug("worldengine stop skipped: %s", exc)
            finally:
                self._world_id = None
