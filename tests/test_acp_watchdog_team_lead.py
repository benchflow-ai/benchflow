"""A team lead waiting on its workers stays alive on the team's heartbeat.

Guards the EN-1651 finding from the 2026-12-24 eval (two four-agent team
trials). Both "Agent idle for 600s ... model requests in flight: 0" endings
were real hangs: the team's ACP driver raised in its own stop path and never
answered the prompt, so its once-a-minute "[team] at work" thought stopped.
While a team works, the driver sends that heartbeat, so a waiting lead needs
no keepalive from child processes or files; one would have held both hung
trials to the wall clock.
"""

from __future__ import annotations

from benchflow.acp.session import ACPSession
from benchflow.acp.watchdog import IdleWatchdog


def _beat(session: ACPSession) -> None:
    session.handle_update(
        {
            "sessionUpdate": "agent_thought_chunk",
            "content": {
                "type": "text",
                "text": "[team] at work: a2, a3; parts: 1 done, 2 open; "
                "1,208,493 tokens; 14 minutes left\n",
            },
        }
    )


def _watchdog(session: ACPSession) -> IdleWatchdog:
    return IdleWatchdog.start(
        session, idle_timeout_sec=600, wall_timeout_sec=7200, now=0
    )


def test_the_teams_heartbeat_keeps_a_waiting_lead_alive():
    session = ACPSession("team")
    watchdog = _watchdog(session)
    for now in range(60, 7201, 60):
        _beat(session)
        watchdog.observe(session, now=now)
        assert not watchdog.idle_expired(now)


def test_a_driver_that_stops_beating_is_idle_after_one_budget():
    session = ACPSession("team")
    watchdog = _watchdog(session)
    _beat(session)
    watchdog.observe(session, now=60)
    watchdog.observe(session, now=659)
    assert not watchdog.idle_expired(659)
    watchdog.observe(session, now=660)
    assert watchdog.idle_expired(660)
    assert "model requests in flight: 0" in str(
        watchdog.timeout_error(session, now=660)
    )
