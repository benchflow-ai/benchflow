from __future__ import annotations

import json
from datetime import datetime

from benchflow._utils.evaluation_results import (
    rollout_result_payload,
    skill_invocation_summary,
)
from benchflow.acp.session import ACPSession
from benchflow.models import RolloutResult
from benchflow.rollout import _build_rollout_result
from benchflow.trajectories.metrics import count_skill_invocations


def test_skill_invocation_count_uses_structured_tool_calls_only() -> None:
    """Guards issue #507: skill counts must not come from agent display text."""
    trajectory = [
        {
            "type": "tool_call",
            "kind": "bash",
            "title": "Use the data-cleaning skill",
        },
        {"type": "agent_message", "text": "Invoking Skill(data-cleaning)"},
        {"type": "tool_call", "kind": "skill", "title": "data-cleaning"},
    ]

    assert count_skill_invocations(trajectory) == 1


def test_skill_invocation_count_accepts_openhands_invoke_skill_content() -> None:
    """Guards issue #507: OpenHands invoke_skill ACP calls count as skills."""
    trajectory = [
        {
            "type": "tool_call",
            "kind": "other",
            "title": "Load PDF skill for processing",
            "status": "completed",
            "content": [
                {
                    "content": {
                        "type": "text",
                        "text": "Tool: invoke_skill\nResult:\n[skill: pdf]\n# PDF Guide",
                    },
                    "type": "content",
                }
            ],
        }
    ]

    assert count_skill_invocations(trajectory) == 1


def test_skill_invocation_count_ignores_non_skill_tool_output_mentions() -> None:
    """Guards issue #507: ordinary tool output is not a skill invocation."""
    trajectory = [
        {
            "type": "tool_call",
            "kind": "bash",
            "title": "cat log.txt",
            "content": [
                {
                    "content": {
                        "type": "text",
                        "text": "Tool: invoke_skill\nResult:\n[skill: pdf]",
                    },
                    "type": "content",
                }
            ],
        },
        {
            "type": "agent_message",
            "text": "Tool: invoke_skill\nResult:\n[skill: marker]",
        },
    ]

    assert count_skill_invocations(trajectory) == 0


def test_skill_invocation_count_ignores_mid_output_skill_marker() -> None:
    """Guards #507: an unclassified tool whose output merely mentions the
    invoke_skill marker mid-stream is not counted; only a result whose text
    *begins* with the tool header is a legacy skill invocation."""
    trajectory = [
        {
            "type": "tool_call",
            "kind": "other",
            "title": "grep invoke_skill logs/",
            "content": [
                {
                    "content": {
                        "type": "text",
                        "text": "logs/run.txt:42:Tool: invoke_skill\n[skill: pdf]",
                    },
                    "type": "content",
                }
            ],
        }
    ]

    assert count_skill_invocations(trajectory) == 0


def test_skill_invocation_count_ignores_marker_in_nested_metadata() -> None:
    """Guards #507: marker text buried in non-text tool-call metadata (diffs,
    locations, raw inputs) is ignored — only structured text result blocks
    are inspected."""
    trajectory = [
        {
            "type": "tool_call",
            "kind": "other",
            "title": "edit notes.md",
            "content": [
                {
                    "type": "diff",
                    "path": "notes.md",
                    "oldText": "",
                    "newText": "Tool: invoke_skill\nResult:\n[skill: pdf]",
                },
                {
                    "type": "content",
                    "content": {
                        "type": "text",
                        "text": "Applied edit to notes.md",
                    },
                },
            ],
        }
    ]

    assert count_skill_invocations(trajectory) == 0


def test_skill_invocation_count_accepts_opencode_skill_content_envelope() -> None:
    """Guards the fix from PR #939 (issue #998): opencode reports a skill call
    as kind="other" / title="skill" with the skill body in a <skill_content>
    envelope. Neither the canonical kind nor the OpenHands header is present,
    so before PR #939 every opencode with-skill rollout reported
    n_skill_invocations=0."""
    trajectory = [
        {
            "type": "tool_call",
            "tool_call_id": "call_D3Vsvu3AN2TVSjfUuJpeDJdF",
            "kind": "other",
            "title": "skill",
            "status": "completed",
            "content": [
                {
                    "type": "content",
                    "content": {
                        "type": "text",
                        "text": (
                            '<skill_content name="polar-electrostatics-mentor">\n'
                            "# Skill: polar-electrostatics-mentor\n"
                        ),
                    },
                }
            ],
        }
    ]

    assert count_skill_invocations(trajectory) == 1


def test_skill_invocation_count_ignores_quoted_skill_content_envelope() -> None:
    """Guards the fix from PR #939: the <skill_content> envelope counts only
    when it opens the tool result. A tool that greps for the tag is not a
    skill invocation."""
    trajectory = [
        {
            "type": "tool_call",
            "kind": "other",
            "title": "grep skill_content trajectory.jsonl",
            "content": [
                {
                    "type": "content",
                    "content": {
                        "type": "text",
                        "text": 'trajectory.jsonl:8:<skill_content name="pdf">',
                    },
                }
            ],
        }
    ]

    assert count_skill_invocations(trajectory) == 0


def test_skill_titled_tool_with_real_kind_is_not_a_skill_invocation() -> None:
    """Guards the fix from PR #939: title="skill" is honored only for
    unclassified kinds. A read/execute tool that happens to be titled "skill"
    keeps its declared identity, so no-skill rollouts cannot be contaminated
    by a filename."""
    trajectory = [
        {"type": "tool_call", "kind": "read", "title": "skill"},
        {"type": "tool_call", "kind": "execute", "title": "Skill"},
    ]

    assert count_skill_invocations(trajectory) == 0


def test_areal_skill_load_in_capture_and_rescan() -> None:
    """Cover the ACP projection in AReaL-Harness commit e5a1c26c6af0."""
    opening = {
        "sessionUpdate": "tool_call",
        "toolCallId": "load-1",
        "title": "skill_load",
        "kind": "other",
        "status": "in_progress",
    }
    session = ACPSession("test")
    session.handle_update(opening)
    session.handle_update(
        {**opening, "sessionUpdate": "tool_call_update", "status": "completed"}
    )
    assert [call.kind for call in session.tool_calls] == ["skill"]

    # Older exports retain the original ACP kind. A load is distinct from
    # discovery and attachment reads, even in the same trajectory.
    events = [
        {"type": "tool_call", "kind": "other", "title": "skill_list"},
        {"type": "tool_call", "kind": "other", "title": "skill_load"},
        {"type": "tool_call", "kind": "other", "title": "skill_resource_read"},
    ]
    assert count_skill_invocations(events) == 1
    assert (
        count_skill_invocations([{"type": "tool_call", "tool_name": "skill_load"}]) == 1
    )


def test_skill_load_title_respects_declared_kind() -> None:
    """Keep the PR #939 title guard for files and commands named skill_load."""
    events = [
        {"type": "tool_call", "kind": "read", "title": "skill_load"},
        {"type": "tool_call", "kind": "execute", "title": "skill_load"},
        {"type": "agent_message", "text": "skill_load"},
    ]
    assert count_skill_invocations(events) == 0


def test_skill_invocation_count_accepts_opencode_export_appended_title() -> None:
    """Guards the fix from PR #939 (issue #998): a trajectory export can append
    the serialized arguments to the title (``skill {"name": ...}``), so the
    bare-title branch cannot see it and the <skill_content> envelope alone
    must carry the count."""
    trajectory = [
        {
            "type": "tool_call",
            "kind": "other",
            "title": 'skill {"name": "transmon-calibration-chain"}',
            "status": "completed",
            "content": [
                {
                    "type": "content",
                    "content": {
                        "type": "text",
                        "text": (
                            '<skill_content name="transmon-calibration-chain">\n'
                            "# Skill: transmon-calibration-chain\n"
                        ),
                    },
                }
            ],
        }
    ]

    assert count_skill_invocations(trajectory) == 1


def test_skill_invocation_count_accepts_pinned_opencode_markdown_header() -> None:
    """Guards the fix from PR #939: the pinned agent (opencode-ai@1.17.20)
    opens a skill result with a markdown ``## Skill: <name>`` header rather
    than 1.18's <skill_content> element. Combined with an args-appended title
    (issue #998) no title branch applies, so the header alone must carry the
    count."""
    trajectory = [
        {
            "type": "tool_call",
            "kind": "other",
            "title": 'skill {"name": "polar-electrostatics-mentor"}',
            "status": "completed",
            "content": [
                {
                    "type": "content",
                    "content": {
                        "type": "text",
                        "text": (
                            "## Skill: polar-electrostatics-mentor\n\n"
                            "**Base directory**: /skills/polar-electrostatics-mentor\n"
                        ),
                    },
                }
            ],
        }
    ]

    assert count_skill_invocations(trajectory) == 1


def test_skill_invocation_count_accepts_claude_agent_acp_launch_shape() -> None:
    """Guards the fix from PR #939: claude-agent-acp emits a skill launch as
    kind="other" / title="Skill" with a ``Launching skill: <name>`` content
    line. Both the title and the anchored launch line are recognized, so the
    count survives either signal mutating in an export."""
    trajectory = [
        {
            "type": "tool_call",
            "kind": "other",
            "title": "Skill",
            "status": "completed",
            "content": [
                {
                    "type": "content",
                    "content": {
                        "type": "text",
                        "text": "Launching skill: document-extraction",
                    },
                }
            ],
        },
        {
            "type": "tool_call",
            "kind": "other",
            "title": 'Skill {"name": "document-extraction"}',
            "status": "completed",
            "content": [
                {
                    "type": "content",
                    "content": {
                        "type": "text",
                        "text": "Launching skill: document-extraction",
                    },
                }
            ],
        },
    ]

    assert count_skill_invocations(trajectory) == 2


def test_skill_invocation_count_ignores_unanchored_or_real_kind_headers() -> None:
    """Guards the fix from PR #939: the ``## Skill:`` / ``Launching skill:``
    openings count only for unclassified kinds and only when they open the
    tool result. A read tool returning a skill document, or a tool whose
    output quotes a launch line mid-stream, is not a skill invocation."""
    trajectory = [
        {
            "type": "tool_call",
            "kind": "read",
            "title": "read polar-mentor.md",
            "status": "completed",
            "content": [
                {
                    "type": "content",
                    "content": {
                        "type": "text",
                        "text": "## Skill: polar-electrostatics-mentor\n",
                    },
                }
            ],
        },
        {
            "type": "tool_call",
            "kind": "other",
            "title": "tail session.log",
            "status": "completed",
            "content": [
                {
                    "type": "content",
                    "content": {
                        "type": "text",
                        "text": "12:01 agent: Launching skill: pdf\n",
                    },
                }
            ],
        },
    ]

    assert count_skill_invocations(trajectory) == 0


def test_build_rollout_result_writes_skill_invocation_metric(tmp_path) -> None:
    """Guards issue #507: result.json exposes structured skill invocation counts."""
    trajectory = [
        {"type": "user_message", "text": "solve"},
        {"type": "tool_call", "kind": "skill", "title": "calculator"},
        {"type": "tool_call", "kind": "bash", "title": "python solve.py"},
    ]

    result = _build_rollout_result(
        tmp_path,
        task_name="task-a",
        rollout_name="task-a__abc123",
        agent="agentA",
        agent_name="agentA",
        model="test-model",
        n_tool_calls=2,
        prompts=["solve"],
        error=None,
        verifier_error=None,
        trajectory=trajectory,
        partial_trajectory=False,
        rewards={"reward": 1.0},
        started_at=datetime.now(),
        timing={"agent": 1.0},
    )

    payload = json.loads((tmp_path / "result.json").read_text())
    assert result.n_skill_invocations == 1
    assert payload["n_skill_invocations"] == 1
    assert payload["agent_result"]["n_skill_invocations"] == 1


def test_evaluation_payload_and_summary_include_skill_invocations(tmp_path) -> None:
    """Guards issue #507: evaluation artifacts aggregate the canonical metric."""
    result = RolloutResult(
        task_name="task-a",
        rewards={"reward": 1.0},
        trajectory=[
            {"type": "tool_call", "kind": "skill", "title": "calculator"},
            {"type": "tool_call", "kind": "skill", "title": "spreadsheet"},
            {"type": "tool_call", "kind": "bash", "title": "pytest"},
        ],
        n_tool_calls=3,
    )

    payload = rollout_result_payload(
        result,
        source_provenance=None,
        tasks_dir=tmp_path,
        task_name="task-a",
    )
    summary = skill_invocation_summary({"task-a": payload})

    assert payload["n_skill_invocations"] == 2
    assert payload["agent_result"]["n_skill_invocations"] == 2
    assert summary == {"total_skill_invocations": 2, "avg_skill_invocations": 2.0}
