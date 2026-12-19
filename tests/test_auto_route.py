from frack_router.auto_route import (
    AUTO_POLICY_VERSION,
    choose_auto,
    choose_model,
    episode_parts,
    in_tool_loop,
    is_correction,
    label_from_messages,
)


def test_tool_loop_sticks():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "read"}}]},
        {"role": "tool", "content": "ok"},
    ]
    assert in_tool_loop(messages)
    assert choose_model(messages, available={"gpt-5.6-sol", "qwen3.8-27b"}, sticky="gpt-5.6-sol") == "gpt-5.6-sol"


def test_easy_read_goes_lab():
    messages = [
        {"role": "user", "content": "read foo"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "read"}}]},
    ]
    assert choose_model(messages, available={"gpt-5.6-sol", "qwen3.8-27b"}) == "qwen3.8-27b"


def test_initial_easy_prompt_goes_lab_but_change_stays_frontier():
    available = {"gpt-5.6-sol", "qwen3.8-27b"}
    assert choose_model([{"role": "user", "content": "Find where this is defined"}], available=available) == "qwen3.8-27b"
    assert choose_model([{"role": "user", "content": "Find it and fix the bug"}], available=available) == "gpt-5.6-sol"

    decision = choose_auto(
        [{"role": "user", "content": "Find where this is defined"}],
        available=available,
    )
    assert decision.reason == "easy_read_prompt"
    assert decision.policy_version == AUTO_POLICY_VERSION
    assert decision.candidates == ("gpt-5.6-sol", "qwen3.8-27b")


def test_fail_goes_frontier():
    messages = [
        {"role": "user", "content": "fix it"},
        {"role": "tool", "content": "FAILED 3 tests"},
    ]
    assert choose_model(messages, available={"gpt-5.6-sol", "qwen3.8-27b"}) == "gpt-5.6-sol"


def test_creative_and_advanced_tiers_require_strong_signals():
    available = {
        "qwen3.8-27b",
        "gpt-5.6-sol",
        "claude-fable-5-1",
        "gpt-6-astra",
        "claude-opus-5",
    }
    creative = choose_auto(
        [{"role": "user", "content": "Write a cinematic poem with vivid imagery"}],
        available=available,
    )
    assert creative.model == "claude-fable-5-1"
    assert creative.reason == "creative_artifact"

    advanced = choose_auto(
        [
            {
                "role": "user",
                "content": (
                    "Design a distributed system with consistency, concurrency, zero downtime, "
                    "and explicit security boundaries"
                ),
            }
        ],
        available=available,
    )
    assert advanced.model == "gpt-6-astra"
    assert advanced.reason == "advanced_complexity"

    ordinary = choose_auto(
        [{"role": "user", "content": "Write a Python function to parse JSON"}],
        available=available,
    )
    assert ordinary.model == "gpt-5.6-sol"


def test_auto_never_selects_an_undesignated_catalog_model():
    decision = choose_auto(
        [{"role": "user", "content": "implement this"}],
        available={"claude-opus-5", "grok-4.6"},
    )
    assert decision.model == "gpt-5.6-sol"
    assert decision.reason == "no_designated_model_available"


def test_label_fail_and_correction_signal():
    assert label_from_messages([{"role": "tool", "content": "Traceback: boom"}], 200)[0] == "fail"
    assert is_correction("try again, that was wrong")
    assert label_from_messages([{"role": "user", "content": "hi"}], 400)[0] == "infra"


def test_file_reads_do_not_count_as_task_failures():
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "read"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "FAILED 2 tests\nTraceback: boom"},
        {"role": "assistant", "tool_calls": [{"id": "2", "function": {"name": "shell"}}]},
        {"role": "tool", "tool_call_id": "2", "content": "12 passed"},
    ]
    assert label_from_messages(messages, 200)[0] == "pass"


def test_episode_groups_consecutive_user_messages_and_ignores_old_failure():
    messages = [
        {"role": "user", "content": "first prompt"},
        {"role": "user", "content": "additional instruction"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "test"}}]},
        {"role": "tool", "content": "FAILED 2 tests"},
        {"role": "assistant", "content": "fixed"},
        {"role": "user", "content": "read the result"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "read"}}]},
    ]
    index, current = episode_parts(messages)
    assert index == 2
    assert current[0]["content"] == "read the result"
    assert choose_model(messages, available={"gpt-5.6-sol", "qwen3.8-27b"}) == "qwen3.8-27b"
