"""Hardening tests for awpredict CLI, contracts, fast_server NaN safety, and planner scoring."""

from __future__ import annotations

import json
import math

import pytest
from awpredict import Fact, cli
from awpredict.core.hypothesis_planner import CausalHypothesis, JEPAHypothesisPlanner
from awpredict.fast_server import _flatten_floats, make_bucket_key


def test_flatten_floats_sanitizes_nan_and_inf_for_quantization():
    vec = _flatten_floats([0.5, float("nan"), float("inf"), float("-inf"), [1.0, float("nan")]])
    assert all(math.isfinite(x) for x in vec)
    assert vec == [0.5, 0.0, 0.0, 0.0, 1.0, 0.0]
    key = make_bucket_key(vec, _flatten_floats(float("nan")))
    assert key.startswith("s:") and "|a:" in key


def test_fact_problems_handles_bool_and_non_finite_confidence():
    f_nan = Fact(memory_scope="t:u:p", relation="r", fact="x", confidence=float("nan"))
    assert any("confidence" in p for p in f_nan.problems())
    f_bool = Fact(memory_scope="t:u:p", relation="r", fact="x", confidence=True)  # type: ignore[arg-type]
    assert any("confidence" in p for p in f_bool.problems())
    f_str = Fact(memory_scope="t:u:p", relation="r", fact="x", confidence="bad")  # type: ignore[arg-type]
    assert any("confidence" in p for p in f_str.problems())


def test_hypothesis_planner_incremental_matches_full_and_handles_bad_prior():
    hyps_inc = [
        CausalHypothesis("h_good", "adds 1", lambda s, a: s + 1, prior=1.0),
        CausalHypothesis("h_bad", "adds 2", lambda s, a: s + 2, prior=float("nan")),
        CausalHypothesis("h_inf", "adds 3", lambda s, a: s + 3, prior=float("inf")),
    ]
    hyps_full = [
        CausalHypothesis("h_good", "adds 1", lambda s, a: s + 1, prior=1.0),
        CausalHypothesis("h_bad", "adds 2", lambda s, a: s + 2, prior=float("nan")),
        CausalHypothesis("h_inf", "adds 3", lambda s, a: s + 3, prior=float("inf")),
    ]
    p_inc = JEPAHypothesisPlanner(hyps_inc)
    p_full = JEPAHypothesisPlanner(hyps_full)

    for step in range(5):
        p_inc.observe(step, 0, step + 1)
        p_full.observe(step, 0, step + 1)
        p_full.score_hypotheses()  # force full recompute

    for hi, hf in zip(p_inc.hypotheses, p_full.hypotheses):
        assert hi.matches == hf.matches
        assert hi.contradictions == hf.contradictions
        assert hi.falsified == hf.falsified
        assert math.isfinite(hi.posterior)
        assert hi.posterior == pytest.approx(hf.posterior, abs=1e-12)


def test_cli_conforms_positional_and_trailing_json_flag(capsys):
    rc = cli.main(["engines", "--json"])
    assert rc == 0
    rows = json.loads(capsys.readouterr().out)
    assert any(r["engine"] == "mlp" for r in rows)

    rc2 = cli.main(["conforms", "awpredict.core.mlp:MLPWorldModel", "--json"])
    assert rc2 == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conforms"] is True
    assert payload["module"] == "awpredict.core.mlp"
    assert payload["name"] == "MLPWorldModel"

    rc_bad = cli.main(["conforms", "no_colon_here"])
    assert rc_bad == 2
