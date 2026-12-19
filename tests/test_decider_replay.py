from frack_router.replay import decider_replay


def _row(**overrides):
    row = {
        "route_reason": "default",
        "route_tier": "workhorse",
        "decider_tier": "workhorse",
        "label": "pass",
        "routed_model": "claude-sonnet-5",
        "prompt_tokens": 1_000_000,
        "completion_tokens": 0,
    }
    row.update(overrides)
    return row


def test_decider_replay_excludes_context_risk_and_prices_tier_shifts():
    out = decider_replay([
        _row(),
        _row(route_reason="context_risk_long", route_tier="strong", decider_tier="free"),
        _row(route_reason="easy_read_prompt", route_tier="free", decider_tier="frontier",
             label="fail", routed_model="qwen3.8-27b"),
        _row(decider_tier="nope"),
    ])
    assert out["excluded_context_risk"] == 1
    assert out["unusable"] == 1
    assert out["eligible"] == 2
    assert out["overall"]["agree"] == 1
    assert out["overall"]["up"] == 1
    assert out["groups"]["easy_read_prompt"]["bad_pct_up"] == 100.0
    assert out["overall"]["actual_usd"] == 2.0
    assert "no provider calls" in out["caveats"]
    assert out["phase3"]["ready"] is False


def test_decider_replay_blocks_a_harmful_upshift_even_with_enough_rows():
    rows = []
    for _ in range(80):
        rows.append(_row(label="pass"))
        rows.append(_row(route_reason="easy_read_prompt", route_tier="free",
                         decider_tier="cheap", label="fail", routed_model="qwen3.8-27b"))
        rows.append(_row(route_reason="advanced_complexity", route_tier="frontier",
                         decider_tier="frontier", label="pass", routed_model="gpt-6-astra"))
    out = decider_replay(rows)
    assert out["eligible"] == 240
    assert any("upshift bad rate" in item for item in out["phase3"]["blockers"])
    assert out["phase3"]["ready"] is False
