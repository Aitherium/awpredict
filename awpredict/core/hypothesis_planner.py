"""JEPA-verified causal hypothesis planner for interactive worlds (ARC-AGI-3 & beyond).

Closes the gap between LLM rule proposals and latent world-model imagination:

  1. Candidate causal hypotheses (proposed by an LLM like AitherZeal-35B or a
     domain hypothesis generator) are scored and falsified against the live
     episode transition buffer in sub-millisecond time *before* burning real
     environment actions.
  2. When multiple surviving hypotheses still disagree, active experiment
     selection picks the single action with maximum expected information gain
     (posterior-weighted outcome disagreement + optional JEPA latent surprise).
  3. Once a causal model survives falsification, deterministic/ensemble
     planning finds a short verified trajectory to the goal, and immediately
     triggers online falsification + replanning if a live transition violates
     expectation (VoE surprise).

Zero required third-party dependencies at import time (pure Python stdlib).
"""

from __future__ import annotations

import collections
import math
import time
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    Hashable,
    List,
    Optional,
    Sequence,
    Tuple,
)


@dataclass
class ObservedTransition:
    """One ground-truth environment transition."""

    state: Any
    action: Any
    next_state: Any
    reward: float = 0.0
    done: bool = False
    wm_surprise: Optional[float] = None


@dataclass
class CausalHypothesis:
    """A falsifiable causal rule hypothesis over environment transitions.

    ``predict_fn(state, action)`` returns the predicted next state (or an
    abstract feature/effect tuple comparable via ``match_fn``).
    """

    hypothesis_id: str
    description: str
    predict_fn: Callable[[Any, Any], Any]
    prior: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Live Bayesian / falsification bookkeeping
    log_likelihood: float = 0.0
    posterior: float = 0.0
    matches: int = 0
    contradictions: int = 0
    falsified: bool = False

    def reset_stats(self) -> None:
        self.log_likelihood = 0.0
        self.posterior = 0.0
        self.matches = 0
        self.contradictions = 0
        self.falsified = False


def _default_match(pred: Any, actual: Any) -> float:
    """Return similarity in [0.0, 1.0] between predicted and actual state."""
    if pred == actual:
        return 1.0
    if (
        isinstance(pred, (tuple, list))
        and isinstance(actual, (tuple, list))
        and len(pred) == len(actual)
        and len(pred) > 0
    ):
        same = sum(1 for a, b in zip(pred, actual) if a == b)
        return same / len(pred)
    return 0.0


def _state_key(state: Any) -> Hashable:
    """Convert common grid/dict/sequence states into a hashable key for planning."""
    if isinstance(state, Hashable):
        try:
            hash(state)
            return state
        except TypeError:
            pass
    if isinstance(state, dict):
        return tuple(sorted((k, _state_key(v)) for k, v in state.items()))
    if isinstance(state, (list, tuple)):
        return tuple(_state_key(v) for v in state)
    if hasattr(state, "tolist") and callable(state.tolist):
        return _state_key(state.tolist())
    return repr(state)


class JEPAHypothesisPlanner:
    """Replay-buffer + JEPA-surprise hypothesis falsifier & active planner.

    Parameters
    ----------
    hypotheses:
        Initial pool of candidate :class:`CausalHypothesis` objects.
    world_model:
        Optional ``awpredict.contracts.WorldModel`` instance used to provide
        epistemic surprise bonuses during active experiment selection and
        VoE detection when all symbolic hypotheses fail.
    match_fn:
        Function ``(predicted, actual) -> score in [0, 1]``. A score >=
        ``match_threshold`` counts as a consistent match; below counts as a
        contradiction.
    match_threshold:
        Minimum similarity score to consider a transition consistent.
    noise_epsilon:
        Likelihood assigned to a contradicting transition (used for Bayesian
        posterior updates). Small values (e.g. ``1e-3``) aggressively downweight
        contradicted rules while still allowing soft recovery if rules shift.
    strict_falsify_after:
        Mark a hypothesis ``falsified=True`` once it accumulates this many
        contradictions on the active buffer window.
    window_size:
        Sliding window of recent transitions scored during online adaptation
        (keeps non-stationary rule flips recoverable).
    """

    def __init__(
        self,
        hypotheses: Sequence[CausalHypothesis] = (),
        world_model: Any = None,
        match_fn: Callable[[Any, Any], float] = _default_match,
        match_threshold: float = 0.999,
        noise_epsilon: float = 1e-3,
        strict_falsify_after: int = 1,
        window_size: int = 128,
        voe_surprise_threshold: float = 1.5,
    ) -> None:
        self._hypotheses: List[CausalHypothesis] = list(hypotheses)
        self.world_model = world_model
        self.match_fn = match_fn
        self.match_threshold = float(match_threshold)
        self.noise_epsilon = max(1e-9, min(0.49, float(noise_epsilon)))
        self.strict_falsify_after = max(1, int(strict_falsify_after))
        self.window_size = max(1, int(window_size))
        self.voe_surprise_threshold = float(voe_surprise_threshold)

        self._buffer: Deque[ObservedTransition] = collections.deque(
            maxlen=self.window_size
        )
        self._total_transitions: int = 0
        self._voe_events: int = 0
        self._last_score_ms: float = 0.0
        self._incremental_valid: bool = False
        self._normalize_priors()

    @staticmethod
    def _safe_prior(prior: Any) -> float:
        try:
            val = float(prior)
        except (TypeError, ValueError):
            return 1e-12
        if not math.isfinite(val) or val <= 0.0:
            return 1e-12
        return max(1e-12, val)

    @property
    def hypotheses(self) -> List[CausalHypothesis]:
        return list(self._hypotheses)

    @property
    def surviving_hypotheses(self) -> List[CausalHypothesis]:
        alive = [h for h in self._hypotheses if not h.falsified]
        alive.sort(key=lambda h: h.posterior, reverse=True)
        return alive

    @property
    def voe_events(self) -> int:
        return self._voe_events

    @property
    def last_score_ms(self) -> float:
        return self._last_score_ms

    def add_hypotheses(self, hypotheses: Sequence[CausalHypothesis]) -> None:
        """Add new candidate hypotheses and immediately score them on the buffer."""
        existing = {h.hypothesis_id for h in self._hypotheses}
        for h in hypotheses:
            if h.hypothesis_id not in existing:
                self._hypotheses.append(h)
                existing.add(h.hypothesis_id)
        self._incremental_valid = False
        self.score_hypotheses()

    def _normalize_priors(self) -> None:
        if not self._hypotheses:
            return
        priors = [self._safe_prior(h.prior) for h in self._hypotheses]
        total = sum(priors) or 1.0
        for h, p in zip(self._hypotheses, priors):
            h.posterior = p / total

    def observe(
        self,
        state: Any,
        action: Any,
        next_state: Any,
        reward: float = 0.0,
        done: bool = False,
        update_world_model: bool = True,
    ) -> Dict[str, Any]:
        """Record a real transition, detect VoE, and re-score all hypotheses."""
        wm_surprise: Optional[float] = None
        if self.world_model is not None and getattr(self.world_model, "ok", False):
            try:
                wm_surprise = self.world_model.surprise(state, action, next_state)
            except Exception:
                wm_surprise = None
            if update_world_model:
                try:
                    self.world_model.observe(state, action, next_state)
                except Exception:
                    pass

        # Detect Violation of Expectation against the current MAP hypothesis
        map_before = self.best_hypothesis()
        map_contradicted = False
        if map_before is not None and self._total_transitions > 0:
            try:
                pred = map_before.predict_fn(state, action)
                sim = self.match_fn(pred, next_state)
            except Exception:
                sim = 0.0
            if sim < self.match_threshold:
                map_contradicted = True

        wm_voe = (
            wm_surprise is not None and wm_surprise >= self.voe_surprise_threshold
        )
        voe_triggered = False
        if map_contradicted and len(self._buffer) >= 3:
            # Rule flip detected! Keep only this fresh transition in the active
            # falsification window so previously-falsified hypotheses that explain
            # the NEW regime can immediately recover.
            self._buffer.clear()
            self._incremental_valid = False
            self._voe_events += 1
            voe_triggered = True
        elif wm_voe and map_before is None:
            self._voe_events += 1
            voe_triggered = True

        evicted = len(self._buffer) >= self.window_size
        tr = ObservedTransition(
            state=state,
            action=action,
            next_state=next_state,
            reward=float(reward),
            done=bool(done),
            wm_surprise=wm_surprise,
        )
        self._buffer.append(tr)
        self._total_transitions += 1
        if self._incremental_valid and not evicted:
            summary = self._score_incremental(tr)
        else:
            summary = self.score_hypotheses()
        summary["voe_triggered"] = voe_triggered
        summary["wm_surprise"] = wm_surprise
        return summary

    def _finish_scoring(self, log_scores: List[float], t0: float) -> Dict[str, Any]:
        # Log-sum-exp normalization for numerically stable posteriors
        max_ll = max(log_scores)
        weights = [math.exp(ll - max_ll) for ll in log_scores]
        denom = sum(weights) or 1.0
        for h, w in zip(self._hypotheses, weights):
            h.posterior = w / denom

        # If every hypothesis was strictly falsified (e.g. noisy step), keep the
        # minimum-contradiction hypothesis selectable via posterior while still
        # flagging all as falsified unless buffer is cleared on VoE.
        best = self.best_hypothesis()
        self._last_score_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "num_hypotheses": len(self._hypotheses),
            "num_surviving": len(self.surviving_hypotheses),
            "best_id": best.hypothesis_id if best is not None else None,
            "best_posterior": best.posterior if best is not None else 0.0,
            "score_ms": self._last_score_ms,
        }

    def _score_incremental(self, tr: ObservedTransition) -> Dict[str, Any]:
        """Update every hypothesis with one newly-appended transition (exact)."""
        t0 = time.perf_counter()
        if not self._hypotheses:
            self._last_score_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "num_hypotheses": 0,
                "num_surviving": 0,
                "best_id": None,
                "best_posterior": 0.0,
                "score_ms": self._last_score_ms,
            }

        log_match = math.log(1.0 - self.noise_epsilon)
        log_miss = math.log(self.noise_epsilon)
        log_scores: List[float] = []
        match_fn = self.match_fn
        thresh = self.match_threshold
        strict_n = self.strict_falsify_after
        st, act, nxt = tr.state, tr.action, tr.next_state

        for h in self._hypotheses:
            try:
                pred = h.predict_fn(st, act)
                sim = match_fn(pred, nxt)
            except Exception:
                sim = 0.0
            if sim >= thresh:
                h.matches += 1
                h.log_likelihood += log_match
            else:
                h.contradictions += 1
                h.log_likelihood += log_miss
            h.falsified = h.contradictions >= strict_n
            log_scores.append(h.log_likelihood)

        return self._finish_scoring(log_scores, t0)

    def score_hypotheses(self) -> Dict[str, Any]:
        """Score & falsify all candidate hypotheses against the active buffer.

        Runs in sub-millisecond time without touching the live environment.
        """
        t0 = time.perf_counter()
        if not self._hypotheses:
            self._incremental_valid = True
            self._last_score_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "num_hypotheses": 0,
                "num_surviving": 0,
                "best_id": None,
                "best_posterior": 0.0,
                "score_ms": self._last_score_ms,
            }

        log_match = math.log(1.0 - self.noise_epsilon)
        log_miss = math.log(self.noise_epsilon)
        log_scores: List[float] = []
        match_fn = self.match_fn
        thresh = self.match_threshold
        strict_n = self.strict_falsify_after

        for h in self._hypotheses:
            h.reset_stats()
            ll = math.log(self._safe_prior(h.prior))
            for tr in self._buffer:
                try:
                    pred = h.predict_fn(tr.state, tr.action)
                    sim = match_fn(pred, tr.next_state)
                except Exception:
                    sim = 0.0
                if sim >= thresh:
                    h.matches += 1
                    ll += log_match
                else:
                    h.contradictions += 1
                    ll += log_miss
            h.log_likelihood = ll
            h.falsified = h.contradictions >= strict_n
            log_scores.append(ll)

        self._incremental_valid = True
        return self._finish_scoring(log_scores, t0)

    def best_hypothesis(self) -> Optional[CausalHypothesis]:
        """Return highest-posterior surviving hypothesis (or best overall fallback)."""
        alive = self.surviving_hypotheses
        if alive:
            return alive[0]
        if not self._hypotheses:
            return None
        return max(self._hypotheses, key=lambda h: h.posterior)

    def select_discriminating_action(
        self,
        state: Any,
        actions: Sequence[Any],
        wm_surprise_weight: float = 0.15,
    ) -> Tuple[Any, float]:
        """Pick the action that maximally splits surviving competing hypotheses.

        Computes the Shannon entropy of the posterior-weighted predicted next
        states across surviving hypotheses (maximum expected information gain).
        """
        if not actions:
            raise ValueError("actions must be non-empty")

        alive = self.surviving_hypotheses
        if len(alive) <= 1:
            return actions[0], 0.0

        total_p = sum(h.posterior for h in alive) or 1.0
        best_action = actions[0]
        best_score = -1.0

        for act in actions:
            outcome_mass: Dict[Hashable, float] = {}
            for h in alive:
                p = h.posterior / total_p
                try:
                    pred = h.predict_fn(state, act)
                    key = _state_key(pred)
                except Exception:
                    key = ("__err__", h.hypothesis_id)
                outcome_mass[key] = outcome_mass.get(key, 0.0) + p

            # Entropy of predicted outcome distribution (bits)
            entropy = 0.0
            for mass in outcome_mass.values():
                if mass > 1e-12:
                    entropy -= mass * math.log2(mass)

            # Optional JEPA epistemic bonus when world model is available
            wm_bonus = 0.0
            if (
                wm_surprise_weight > 0.0
                and self.world_model is not None
                and getattr(self.world_model, "ok", False)
            ):
                try:
                    z = self.world_model.encode(state)
                    z_pred = self.world_model.predict(z, act)
                    if z is not None and z_pred is not None:
                        # Prefer actions with non-trivial predicted latent motion
                        diff = _latent_l2(z, z_pred)
                        wm_bonus = wm_surprise_weight * min(1.0, diff)
                except Exception:
                    wm_bonus = 0.0

            score = entropy + wm_bonus
            if score > best_score:
                best_score = score
                best_action = act

        return best_action, best_score

    def plan_to_goal(
        self,
        state: Any,
        goal_fn: Callable[[Any], bool],
        actions: Sequence[Any],
        max_depth: int = 32,
        max_expansions: int = 2048,
        hypothesis: Optional[CausalHypothesis] = None,
    ) -> Optional[List[Any]]:
        """BFS shortest-path plan under a verified causal hypothesis."""
        h = hypothesis or self.best_hypothesis()
        if h is None:
            return None
        if goal_fn(state):
            return []

        start_key = _state_key(state)
        visited = {start_key}
        queue: Deque[Tuple[Any, List[Any]]] = collections.deque([(state, [])])
        expansions = 0

        while queue and expansions < max_expansions:
            cur_state, path = queue.popleft()
            if len(path) >= max_depth:
                continue
            expansions += 1
            for act in actions:
                try:
                    nxt = h.predict_fn(cur_state, act)
                except Exception:
                    continue
                nxt_path = path + [act]
                if goal_fn(nxt):
                    return nxt_path
                key = _state_key(nxt)
                if key not in visited:
                    visited.add(key)
                    queue.append((nxt, nxt_path))

        return None

    def act(
        self,
        state: Any,
        goal_fn: Callable[[Any], bool],
        actions: Sequence[Any],
        confidence_threshold: float = 0.85,
        max_plan_depth: int = 32,
    ) -> Tuple[Any, str]:
        """Unified closed-loop policy: disambiguate first, then execute verified plan.

        Returns ``(chosen_action, mode)`` where ``mode`` is one of:
        ``"disambiguate"``, ``"plan"``, or ``"fallback"``.
        """
        alive = self.surviving_hypotheses
        if len(alive) > 1 and alive[0].posterior < confidence_threshold:
            act, info_gain = self.select_discriminating_action(state, actions)
            if info_gain > 1e-6:
                return act, "disambiguate"

        plan = self.plan_to_goal(
            state=state,
            goal_fn=goal_fn,
            actions=actions,
            max_depth=max_plan_depth,
        )
        if plan:
            return plan[0], "plan"

        # If MAP cannot reach goal yet, try active disambiguation across remaining
        if len(alive) > 1:
            act, _ = self.select_discriminating_action(state, actions)
            return act, "disambiguate"

        return actions[0], "fallback"


def _latent_l2(a: Any, b: Any) -> float:
    if hasattr(a, "detach") and callable(a.detach):
        a = a.detach().cpu().reshape(-1).tolist()
    if hasattr(b, "detach") and callable(b.detach):
        b = b.detach().cpu().reshape(-1).tolist()
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))
    return 0.0
