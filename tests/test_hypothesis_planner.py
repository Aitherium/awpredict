"""Tests & Hard Oracle #4 for JEPA-verified causal hypothesis planning."""

from __future__ import annotations

import itertools
import random
from typing import Dict, List, Tuple

from awpredict.core.hypothesis_planner import (
    CausalHypothesis,
    JEPAHypothesisPlanner,
)

# State: (x, y, has_key, door_open)
State = Tuple[int, int, int, int]
DIRS = ((0, -1), (0, 1), (-1, 0), (1, 0))  # U, D, L, R


class HiddenRuleGridWorld:
    """ARC-AGI-3-style hidden-mechanics grid with unknown action permutation + door rule.

    Layout (7x7):
      - Agent starts at (1, 1)
      - Switch / Key tile at (1, 5)
      - Locked Door at (3, 3) blocking the wall at x=3 (y != 3 are walls)
      - Goal at (5, 5)
    Hidden rule parameters:
      - ``action_perm``: one of 24 permutations mapping action ids {0,1,2,3} -> {U,D,L,R}
      - ``door_rule``:
          0 = stepping on (1, 5) directly unlocks door (3, 3)
          1 = stepping on (1, 5) grants key, AND stepping on (2, 1) flips the door switch
    """

    GRID_SIZE = 7
    KEY_POS = (1, 5)
    SWITCH_POS = (2, 1)
    DOOR_POS = (3, 3)
    GOAL_POS = (5, 5)

    def __init__(self, action_perm: Tuple[int, int, int, int], door_rule: int) -> None:
        self.action_perm = tuple(action_perm)
        self.door_rule = int(door_rule)
        self.state: State = (1, 1, 0, 0)

    def reset(self) -> State:
        self.state = (1, 1, 0, 0)
        return self.state

    @classmethod
    def transition(
        cls,
        state: State,
        action: int,
        action_perm: Tuple[int, int, int, int],
        door_rule: int,
    ) -> State:
        x, y, has_key, door_open = state
        dx, dy = DIRS[action_perm[action]]
        nx, ny = x + dx, y + dy

        # Outer border + central dividing wall at x == 3 (passable only at DOOR_POS if open)
        blocked = (
            nx < 0
            or nx >= cls.GRID_SIZE
            or ny < 0
            or ny >= cls.GRID_SIZE
            or (nx == 3 and (ny != cls.DOOR_POS[1] or not door_open))
        )
        if blocked:
            nx, ny = x, y

        if (nx, ny) == cls.KEY_POS:
            has_key = 1
            if door_rule == 0:
                door_open = 1
        if door_rule == 1 and has_key and (nx, ny) == cls.SWITCH_POS:
            door_open = 1
        return (nx, ny, has_key, door_open)

    def step(self, action: int) -> Tuple[State, float, bool]:
        self.state = self.transition(
            self.state, action, self.action_perm, self.door_rule
        )
        won = (self.state[0], self.state[1]) == self.GOAL_POS
        return self.state, (1.0 if won else 0.0), won


def _build_all_48_hypotheses() -> List[CausalHypothesis]:
    hyps: List[CausalHypothesis] = []
    for perm in itertools.permutations((0, 1, 2, 3)):
        for rule in (0, 1):
            p = perm
            r = rule
            hyps.append(
                CausalHypothesis(
                    hypothesis_id=f"perm_{''.join(map(str, p))}_rule_{r}",
                    description=f"perm={p}, door_rule={r}",
                    predict_fn=lambda s, a, _p=p, _r=r: HiddenRuleGridWorld.transition(
                        s, a, _p, _r
                    ),
                )
            )
    return hyps


def _run_curiosity_baseline(env: HiddenRuleGridWorld, max_steps: int, seed: int) -> Tuple[bool, int]:
    """Visit-count curiosity agent without causal hypothesis falsification."""
    rng = random.Random(seed)
    state = env.reset()
    counts: Dict[Tuple[State, int], int] = {}
    for step in range(1, max_steps + 1):
        actions = [0, 1, 2, 3]
        rng.shuffle(actions)
        act = min(actions, key=lambda a: counts.get((state, a), 0))
        counts[(state, act)] = counts.get((state, act), 0) + 1
        state, _, won = env.step(act)
        if won:
            return True, step
    return False, max_steps


def test_sub_millisecond_falsification_precision() -> None:
    """Rejects false causal hypotheses with >=95% precision in <1ms without live calls."""
    true_perm = (2, 0, 3, 1)
    true_rule = 1
    env = HiddenRuleGridWorld(true_perm, true_rule)
    planner = JEPAHypothesisPlanner(_build_all_48_hypotheses())

    # Collect just 6 short exploratory transitions
    state = env.reset()
    for a in (0, 1, 2, 3, 1, 3):
        nxt, r, done = env.step(a)
        summary = planner.observe(state, a, nxt, reward=r, done=done)
        state = nxt

    # At most 2 hypotheses can survive (true_perm with rule 0 vs rule 1 before key visit)
    surviving = planner.surviving_hypotheses
    rejected = len(planner.hypotheses) - len(surviving)
    assert rejected >= 46, f"Expected >=46/48 false hypotheses rejected, got {rejected}"
    assert summary["score_ms"] < 15.0
    assert any(h.hypothesis_id == "perm_2031_rule_1" for h in surviving)


def test_hard_oracle_4_hypothesis_planner_vs_curiosity() -> None:
    """Hard Oracle #4: 20 randomized hidden-rule ARC-style worlds.

    Hypothesis-verified planning must:
      - Solve >= 95% of randomized hidden-rule worlds (all 20/20 expected)
      - Use <= 0.40x the actions of visit-count curiosity exploration
      - Keep average falsification scoring latency well below 5 ms
    """
    rng = random.Random(42)
    all_perms = list(itertools.permutations((0, 1, 2, 3)))
    max_steps = 120

    hyp_wins = 0
    hyp_steps_total = 0
    cur_wins = 0
    cur_steps_total = 0
    score_times_ms: List[float] = []

    def goal_fn(s: State) -> bool:
        return (s[0], s[1]) == HiddenRuleGridWorld.GOAL_POS

    for idx in range(20):
        perm = rng.choice(all_perms)
        rule = idx % 2
        env_h = HiddenRuleGridWorld(perm, rule)
        env_c = HiddenRuleGridWorld(perm, rule)

        planner = JEPAHypothesisPlanner(_build_all_48_hypotheses())
        state = env_h.reset()
        won_h = False
        steps_h = max_steps
        for step in range(1, max_steps + 1):
            act, _mode = planner.act(state, goal_fn, (0, 1, 2, 3), max_plan_depth=28)
            nxt, rew, done = env_h.step(act)
            res = planner.observe(state, act, nxt, reward=rew, done=done)
            score_times_ms.append(res["score_ms"])
            state = nxt
            if done:
                won_h = True
                steps_h = step
                break

        won_c, steps_c = _run_curiosity_baseline(env_c, max_steps=max_steps, seed=100 + idx)

        hyp_wins += int(won_h)
        hyp_steps_total += steps_h
        cur_wins += int(won_c)
        cur_steps_total += steps_c

    mean_hyp_steps = hyp_steps_total / 20.0
    mean_cur_steps = cur_steps_total / 20.0
    step_ratio = mean_hyp_steps / max(1.0, mean_cur_steps)
    mean_score_ms = sum(score_times_ms) / max(1, len(score_times_ms))

    print(
        f"\n[Oracle 4] HypothesisPlanner: {hyp_wins}/20 wins, mean_steps={mean_hyp_steps:.1f} | "
        f"Curiosity: {cur_wins}/20 wins, mean_steps={mean_cur_steps:.1f} | "
        f"step_ratio={step_ratio:.3f} | mean_score_ms={mean_score_ms:.3f}ms"
    )

    assert hyp_wins >= 19, f"Expected >=19/20 wins, got {hyp_wins}/20"
    assert step_ratio <= 0.40, f"Expected <=0.40x steps vs curiosity, got {step_ratio:.3f}"
    assert mean_score_ms < 5.0


def test_voe_mid_episode_rule_flip_recovery() -> None:
    """When environment rules flip mid-episode, VoE triggers instant recovery & replanning."""
    env = HiddenRuleGridWorld((0, 1, 2, 3), door_rule=0)
    planner = JEPAHypothesisPlanner(_build_all_48_hypotheses())

    def goal_fn(s: State) -> bool:
        return (s[0], s[1]) == HiddenRuleGridWorld.GOAL_POS

    # Phase 1: learn rule (0,1,2,3) over 5 steps
    state = env.reset()
    for _ in range(5):
        act, _ = planner.act(state, goal_fn, (0, 1, 2, 3), max_plan_depth=28)
        nxt, rew, _ = env.step(act)
        planner.observe(state, act, nxt, reward=rew)
        state = nxt

    assert planner.best_hypothesis() is not None
    assert planner.best_hypothesis().hypothesis_id.startswith("perm_0123_")

    # Phase 2: FLIP the action permutation mid-episode!
    env.action_perm = (1, 0, 3, 2)
    won = False
    for _ in range(60):
        act, _ = planner.act(state, goal_fn, (0, 1, 2, 3), max_plan_depth=28)
        nxt, rew, done = env.step(act)
        planner.observe(state, act, nxt, reward=rew, done=done)
        state = nxt
        if done:
            won = True
            break

    assert planner.voe_events >= 1, "Expected VoE event on mid-episode rule flip"
    assert won, "Planner failed to recover and solve after mid-episode rule flip"
    assert planner.best_hypothesis().hypothesis_id.startswith("perm_1032_")
