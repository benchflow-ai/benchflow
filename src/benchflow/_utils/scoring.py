"""Pure scoring and classification helpers — no external dependencies."""

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any, Literal

from benchflow.diagnostics import (
    DIAGNOSTIC_REASON_IDLE_TIMEOUT,
    TRANSIENT_SANDBOX_TRANSPORT_MARKER,
)
from benchflow.rewards.validation import REWARD_OUT_OF_RANGE

# Error category constants
INSTALL_FAILED = "install_failure"
PIPE_CLOSED = "pipe_closed"
ACP_ERROR = "acp_error"
IDLE_TIMEOUT = DIAGNOSTIC_REASON_IDLE_TIMEOUT
INFRA_ERROR = "infra_failure"
SANDBOX_SETUP = "sandbox_setup"
KEPT_SERVICE_FREEZER = "kept_service_freezer"
RUNTIME_SEALING = "runtime_sealing"
GUARD_TIMEOUT = "guard_timeout"
#: A step of the trial that is not the agent's turn (setup, sandbox start,
#: agent install, BenchFlow's set-up for the turn, a multi-step task's step
#: set-up and soft verify, a script's tear-down, verify) ran out of time.
#: Once the agent's turn ended the trial (its time limit, the host deadline,
#: the trial budget, a model refusal, an output-cap ending), any later
#: failure keeps that ending and is recorded in post_turn_failure_info. The
#: rollout writes the error with PHASE_TIMEOUT_HEADER and the step in
#: brackets. It is the infrastructure's and is retried like INFRA_ERROR;
#: TIMED_OUT stays the agent's own time limit.
PHASE_TIMEOUT = "phase_timeout"
PHASE_TIMEOUT_HEADER = "trial step timed out"
#: The rollout's cleanup failed when nothing before it had ended the trial:
#: the error opens with this, and it is an INFRA_ERROR, retried.
CLEANUP_FAILED_HEADER = "trial cleanup failed"
# BenchFlow's helper container could not add the agent's uid rules to
# main's namespace (verifier_network.install_from_helper; on a loaded host
# its script may never report, "status none"): the sandbox's setup, not the
# agent's turn, which never started (SANDBOX_SETUP, #283): retried, and once
# the retries are spent unscored with the helper's reason. Read
# head-anchored, after the error's class and the firewall's header, before
# every other marker, so an agent's own words quoting it cannot claim it and
# the helper's reason after it ("install failed", "timed out") cannot move it.
_HELPER_RULES_FAILED_HEADER = (
    "benchflow's helper could not add the rules to main's namespace (status "
)
_EGRESS_FIREWALL_HEADER = "failed to enforce sandbox-user egress firewall: "
INVALID_PROVIDER_RESPONSE = "invalid_provider_response"
PROVIDER_AUTH = "provider_auth"
# A provider rate-limit/quota failure that surfaced as a *raised*
# ``AgentProtocolError -32603`` and was sanitized at the ACP boundary
# (``_classify_acp_error``). This is the manifestation of a Bedrock daily token
# cap ("Too many tokens per day"), which crashes the agent and is futile to
# retry in-batch — so it is non-retryable (no retry branch + listed in
# ``RetryConfig.exclude_categories``). A 429 that instead surfaces *silently*
# (zero tokens, no raise) is handled by the post-rollout ``_maybe_classify_api_error``
# path as ``api_error[rate_limit/transient]`` and stays retryable, because a
# self-surfacing throttle self-heals on backoff. The two paths track genuinely
# different failure shapes, so the differing retry verdicts are intentional.
PROVIDER_RATE_LIMIT = "provider_rate_limit"
# A provider *rejected* the request (HTTP 400) and it surfaced as a *raised*
# ``AgentProtocolError -32603`` sanitized at the ACP boundary
# (``_classify_acp_error``). The canonical case is a context-window/token-budget
# overflow (issue #830): the prompt + completion cap exceeds the model's context,
# which is deterministic and futile to retry in-batch. Like ``provider_auth`` it
# is permanent — no retry branch + listed in ``RetryConfig.exclude_categories``.
# A 400 that instead surfaces post-rollout (every captured request failed, zero
# tokens) is classified by ``_maybe_classify_api_error`` as
# ``api_error[rejected_request/permanent]`` and is already non-retryable.
PROVIDER_REJECTED = "provider_rejected"
TIMED_OUT = "timeout"
# Provider API failures detected post-rollout (rate limit, quota, rejected
# request, 5xx). "api_error" is proxy-proven (every captured provider request
# failed); "suspected_api_error" is the zero-signal heuristic (no proxy
# evidence, but the agent ended with zero tokens AND zero tool calls). Both
# null the reward so the slot is excluded from score denominators.
API_ERROR = "api_error"
SUSPECTED_API_ERROR = "suspected_api_error"
# The agent did nothing useful because its integration broke (install, login,
# launch); set by benchflow.integration_health with a named cause, unscored.
AGENT_INTEGRATION = "agent_integration"
# The login the agent runs on has used up its subscription usage (Claude's
# 5-hour or 7-day window, a Codex plan limit): a typed
# benchflow.agents.errors.UsageLimitError. Unscored, never retried (every
# retry on that login fails the same way until the reset), and it stops an
# Evaluation from starting more trials.
USAGE_LIMIT = "usage_limit"
# The task asks for something the selected sandbox cannot run, refused before
# any sandbox starts (benchflow.task.runtime_capabilities, code R401). The
# Rust engine records the same refusal under the same name
# (crates/benchflow-run/src/record.rs, ``category()``). Unscored, never
# retried: another attempt refuses the same way.
UNSUPPORTED_TASK_FEATURE = "unsupported_task_feature"
# A task on BenchFlow's in-package refusal list (benchflow.task.refused_tasks):
# its reference solution fails under one of BenchFlow's always-on
# protections, so it is refused before the turn for every agent. Unscored,
# never retried: another attempt is refused the same way.
TASK_REFUSED = "task_refused"
TASK_REFUSED_HEADER = "task refused before the turn: "
_TASK_REFUSED_CLASS = "taskrefusederror: "
# UnsupportedTaskFeatureError's header. The recorded error is
# describe_exception(e), "UnsupportedTaskFeatureError: Task uses ...", or the
# bare message: the header opens the error either way. Anywhere else it is
# someone else's text: an ACP error is "ACP error <code>: <the agent's
# message>", and the agent must not make its own failure read as the task's
# refusal, which is never retried.
_UNSUPPORTED_TASK_FEATURE_MARKER = (
    "task uses parsed runtime features that benchflow cannot execute"
)
_UNSUPPORTED_TASK_FEATURE_CLASS = "unsupportedtaskfeatureerror: "
# The task's image did not build, for a reason another attempt repeats
# (benchflow.sandbox.image_build.ImageBuildError): the task's problem, never
# retried. Read head-anchored like the refusal above, so docker's or an
# agent's text quoted elsewhere in an error cannot claim it.
IMAGE_BUILD = "image_build"
IMAGE_BUILD_HEADER = "the task's image did not build"
# The registry refused this machine's login for the task's base image
# (benchflow.sandbox.image_build.RegistryAuthError): the user's setup, not
# the task's Dockerfile, never retried (review A-1).
REGISTRY_AUTH = "registry_auth"
REGISTRY_AUTH_HEADER = "the registry refused this machine's login for the base image"
_REGISTRY_AUTH_CLASS = "registryautherror: "
_IMAGE_BUILD_CLASS = "imagebuilderror: "
# The host's disk (the one holding the job folder) is full: the user's to
# fix, never retried (benchflow._utils.disk_space). An errored trial records
# the OSError BenchFlow's own write raised; an unscored one the empty reward
# file the verifier could not fill. Both open with the host's words, never
# the sandbox's: a full disk inside the sandbox is the task's or the agent's.
# A task file that does not load (a task.toml typo, a task.md that does not
# parse, a verifier document or rubric that is invalid): the task's problem,
# never retried; `bench check` names it (DF-p4-upgrader-8). Read from the
# recorded error's class, which opens it (describe_exception).
TASK_CONFIG = "task_config"
# A ``script:`` agent on a built-in backend without the operator-script runner
# (benchflow.agents.scripts.ScriptBackendError): the run's setting, refused
# before any sandbox. Unscored, never retried: another attempt is refused the
# same way. Read from the recorded error's class, which opens it.
SCRIPT_BACKEND = "script_backend"
_SCRIPT_BACKEND_CLASS = "scriptbackenderror: "
_TASK_CONFIG_CLASSES = (
    "taskconfigkeyerror: ",
    "taskdocumentparseerror: ",
    "verifierdocumentparseerror: ",
    "malformedtaskerror: ",
    "reviewrubricerror: ",
)
DISK_FULL = "disk_full"
DISK_FULL_MARKER = "the disk that holds the job folder is full"
# The trial's token or turn budget was spent: the model proxy refused the next
# call and the agent was stopped (benchflow.trial_budget). Its workspace is
# graded, as after a timeout, and it is never retried. Read head-anchored,
# like the refusals above, so an agent's words cannot claim it.
TRIAL_BUDGET = "trial_budget"
_TRIAL_BUDGET_HEADER = "trial budget reached: "
_TRIAL_BUDGET_CLASS = "trialbudgetspenterror: "
_DISK_FULL_HEADS = (
    "unexpected: [errno 28]",
    "[errno 28]",
    "oserror: [errno 28]",
    "diskfullerror: ",
)

# Matched case-insensitively against the error string. Covers the
# human-authored markers plus the sanitized "provider auth failed (HTTP 401)"
# marker injected at the rollout/provider boundary (#546/#564), where the real
# 401/403 is visible only in the proxy trajectory, not the top-level ACP error.
_PROVIDER_AUTH_MARKERS = (
    "permission_denied",
    "leaked",
    "failed to authenticate",
    "invalid bearer token",
    "invalid api key",
    "was rejected as invalid",
    "unauthorized",
    "provider auth failed",
    "http 401",
    "http 403",
)
# Sanitized markers appended by ``_classify_acp_error`` when a raised ACP error
# hides a provider rate-limit (429) or outage (503). Matched case-insensitively
# against the lowercased error, same as the auth markers above.
_PROVIDER_RATE_LIMIT_MARKERS = (
    "provider rate limited",
    "rate limit",
    "too many requests",
    "http 429",
)
_PROVIDER_UNAVAILABLE_MARKERS = (
    "provider unavailable",
    "http 503",
)
# Sanitized marker appended by ``_classify_acp_error`` when a raised ACP error
# hides a provider request rejection (400) — most commonly a context-window
# overflow (#830). Matched case-insensitively, same as the markers above.
_PROVIDER_REJECTED_MARKERS = (
    "provider rejected request",
    "http 400",
)

# Verifier error category constants
VERIFIER_FAILED = "verifier_failure"
VERIFIER_INFRA = "verifier_infra"
VERIFIER_TIMEOUT = "verifier_timeout"
VERIFIER_DEP_INSTALL = "verifier_dep_install"
# The verifier wrote a reward outside the task's range (#1178): the trial
# scores 0 (rollout/_setup.py), the raw number kept in result.json's
# reward_out_of_range_info.
VERIFIER_REWARD_OUT_OF_RANGE = "reward_out_of_range"
# Before 0.10.1, test.sh failing after the verifier's network policy refused
# it packets (benchflow.sandbox.verifier_network) ended the trial unscored, out
# of the mean, never retried; a result.json written then still reads so. Since
# then such a trial is scored as test.sh says and flagged
# (``verifier_network_refused`` in result.json). Read head-anchored:
# BenchFlow's own words, never test.sh's.
VERIFIER_NETWORK_REFUSED = "verifier_network_refused"
_VERIFIER_NETWORK_REFUSED_HEAD = "verifier network refused: "
# test.sh did not start held (no launch record, or NET_ADMIN/NET_RAW at its
# launch): unscored, BenchFlow's refusal, not the solution's verdict.
VERIFIER_LAUNCH_REFUSED = "verifier_launch_refused"
_VERIFIER_LAUNCH_REFUSED_HEAD = "verifier launch refused: "
# The verifier's PATH leaves out a folder of the image's (one a user other
# than root could write, or a relative entry) that the task's required_tools
# contract does not cover, so test.sh did not run: unscored, BenchFlow's
# refusal, never retried (task/verifier_errors.VerifierToolsRefusedError).
VERIFIER_TOOLS_REFUSED = "verifier_tools_refused"
_VERIFIER_TOOLS_REFUSED_HEAD = "verifier tools refused: "
# The verifier's network could not be held (its rules not added or not
# proven), so test.sh did not run, never open instead: unscored, BenchFlow's
# refusal, never retried.
VERIFIER_NETWORK_UNHELD = "verifier_network_unheld"
_VERIFIER_NETWORK_UNHELD_HEAD = "verifier network not held: "
# BenchFlow's network rules for the trial were gone, or their counters went
# back, when proven again at the end of the agent's turn or of test.sh
# (benchflow.sandbox.policy_reproof): unscored, 0 in the every-trial
# mean, never retried, and the job is flagged. Read head-anchored.
NETWORK_POLICY_BREACHED = "network_policy_breached"
_NETWORK_POLICY_BREACHED_HEAD = "network policy breached: "
# The rules could not be proven again (the helper's check did not run), and
# nothing showed a breach: an infrastructure failure, unscored with its
# reason, never charged to the agent as a breach. Read head-anchored.
_NETWORK_POLICY_UNPROVEN_HEAD = "network policy not proven: "


def is_network_policy_breach(verifier_error: str | None) -> bool:
    """Whether *verifier_error* is the ending "network policy breached"."""
    return isinstance(verifier_error, str) and verifier_error.startswith(
        _NETWORK_POLICY_BREACHED_HEAD
    )


def is_verifier_network_refusal(verifier_error: str | None) -> bool:
    """Whether *verifier_error* is the ending "verifier network refused" (a
    result.json written before 0.10.1)."""
    return isinstance(verifier_error, str) and verifier_error.startswith(
        _VERIFIER_NETWORK_REFUSED_HEAD
    )


# Catalogs for fixed-schema exports; reuse the classifier constants rather
# than admitting arbitrary saved text as a category.
OTHER_ERROR = "other"
VERIFIER_OTHER = "verifier_other"
# The warning a trial gets when the verifier's own evidence scored it 0 (a
# reported guard problem, a refusal marker): a failure, not an error, so only
# this warning tells it from a wrong answer.
VERIFIER_SCORED_ZERO = "Verifier scored 0: "
# The verifier error of a final verify that left no reward BenchFlow could use
# (none, an empty, unreadable or non-numeric file): the verifier's error, never
# a silent 0. It is still a failure in every score, as a guard refusal is:
# the reward file is evidence the agent can reach.
NO_USABLE_REWARD = "verifier wrote no usable reward: "
SOLUTION_TRANSFER_REFUSAL = "the solution's outputs cannot reach the verifier: "
SOLUTION_PROVENANCE_REFUSAL = "the solution prevented reward verification: "
PROVENANCE_CHECK_FAILED = "reward provenance check failed: "
# A rubric-reviewed trial's review refuses such a trial with this error, and
# its scoring block keeps it as ``ValueError: <error>`` (review/automatic.py).
_NO_USABLE_REWARD_RE = re.compile(
    r"^(?:\[solver-preserved\] )?(?:ValueError: )?" + re.escape(NO_USABLE_REWARD)
)


VerifierStatus = Literal["infra_refused", "no_usable_reward"]


def verifier_status(rewards: Any, error: str | None) -> VerifierStatus | None:
    """The reason a verifier left no grade, when it refused or failed on infrastructure."""
    if rewards is not None or not isinstance(error, str) or not error:
        return None
    if is_unusable_reward(error):
        return "no_usable_reward"
    if classify_verifier_error(error) == VERIFIER_INFRA:
        return "infra_refused"
    return None


def solution_refused(error: str | None) -> bool:
    """Whether a clean control attributed an output refusal to the solution."""
    match = _NO_USABLE_REWARD_RE.match(error) if isinstance(error, str) else None
    return match is not None and match.string.startswith(
        (SOLUTION_TRANSFER_REFUSAL, SOLUTION_PROVENANCE_REFUSAL), match.end()
    )


def is_unusable_reward(verifier_error: str | None) -> bool:
    """Whether *verifier_error* says the final verify left no usable reward."""
    return isinstance(verifier_error, str) and bool(
        _NO_USABLE_REWARD_RE.match(verifier_error)
    )


# The check before the test command (task/verifier_core.py): the
# verifier's user cannot write the file its output goes to, so test.sh never
# ran. BenchFlow's own failure (on Docker it makes that file on the host, as
# the host's user, before the command), never the task's: verifier setup,
# infrastructure, unscored. Matched at the start only, after the rollout's
# own wrapper, like the guard's errors: no text the agent chose comes first.
VERIFIER_OUTPUT_UNWRITABLE = "the verifier's user cannot write its output file "
_OUTPUT_UNWRITABLE_RE = re.compile(
    r"^(?:\[solver-preserved\] )?verifier crashed: (?:[A-Za-z_][\w.]*: )?"
    r"Verifier setup failed: " + re.escape(VERIFIER_OUTPUT_UNWRITABLE)
)


def is_output_unwritable(verifier_error: str | None) -> bool:
    """Whether *verifier_error* is 's: test.sh never ran because the
    verifier's user could not write its output file."""
    return isinstance(verifier_error, str) and bool(
        _OUTPUT_UNWRITABLE_RE.match(verifier_error)
    )


def grading_timed_out(row: Mapping[str, Any]) -> bool:
    """Whether a result row scored 0 because its tests ran past the verifier's
    time limit (a scored ``verifier_timeout_info``): the agent's slow code, or
    a slow grading machine, so reports name it apart from a wrong answer."""
    info = row.get("verifier_timeout_info")
    return isinstance(info, Mapping) and info.get("scored") is True


#: The provenance record's outcome. Older trials stored a synthetic zero and
#: warning instead of a verifier error. Keep that warning readable on resume.
PROVENANCE_INCOMPLETE = "provenance_incomplete"
PROVENANCE_INCOMPLETE_ZERO = VERIFIER_SCORED_ZERO + "provenance incomplete: "


#: A check of the reward's provenance BenchFlow could not make at all: bfx
#: cannot run in the sandbox (refused before the turn), or the sandbox has no
#: record of its links from before the turn. BenchFlow's gap, never the
#: agent's: unscored, never retried, never a 0.
INTEGRITY_UNAVAILABLE = "integrity_unavailable"
INTEGRITY_UNAVAILABLE_HEADER = "integrity checks unavailable before the turn: "
INTEGRITY_UNAVAILABLE_VERIFIER = "integrity checks unavailable: "
#: The hold's refusal of a start where BenchFlow's waiter (bfx) is not
#: delivered (sandbox._inert_bootstrap.no_waiter_refusal): its head and its
#: cause. The same before-the-turn outcome as an integrity refusal: no score,
#: never retried. Any other refusal of a cover keeps its own class.
HOLD_REFUSAL_HEAD = "sandbox startup refused: BenchFlow holds "
HOLD_WITHOUT_BFX = (
    "bfx is not delivered on this host (no pinned bfx for its architecture, "
    "or BENCHFLOW_BFX_DELIVERY=off)"
)

#: The head of a held ending (``VerifierOutputsHeldError``, its text
#: ``verifier_core._OUTPUTS_HELD``): another user's processes kept writing in
#: the output folder while it was cleared or closed. The verifier's failure,
#: counted, never retried or recovered. Matched at the start only: its detail
# carries the sandbox's stderr, which names the agent's own files.
OUTPUTS_HELD_HEAD = (
    "verifier crashed: VerifierOutputsHeldError: agent processes kept writing in "
    "/logs/verifier"
)


def verifier_ending_is_final(
    verifier_error: str | None, verifier_error_category: str | None
) -> bool:
    """Whether an attempt's verifier ending makes it the trial's result
    whatever its agent-side error (R-812): the output folder held by the
    agent's processes, or a reward's provenance check the run defeated.
    Another attempt would give the agent a second turn."""
    if (
        solution_refused(verifier_error)
        or verifier_error_category == PROVENANCE_INCOMPLETE
    ):
        return True
    return isinstance(verifier_error, str) and verifier_error.removeprefix(
        "[solver-preserved] "
    ).startswith(OUTPUTS_HELD_HEAD)


#: A model BenchFlow can't admit with web access restricted (no hosted web
#: search or retrieval it can confirm), refused before any sandbox: the run's
#: setup, never the sandbox's. Unscored, never retried.
RESTRICTED_MODEL_REFUSED = "restricted_model_refused"
_RESTRICTED_MODEL_CLASSES = ("restrictedmodelrefused: ", "runtimeerror: ")


def provenance_incomplete(row: Mapping[str, Any]) -> bool:
    """Whether a result row scored 0 because a check of its reward's
    provenance did not complete (:data:`PROVENANCE_INCOMPLETE`)."""
    if row.get("verifier_error"):
        return False
    warnings = row.get("warnings")
    return isinstance(warnings, list) and any(
        isinstance(w, str) and w.startswith(PROVENANCE_INCOMPLETE_ZERO)
        for w in warnings
    )


def verifier_scored_zero(row: Mapping[str, Any]) -> bool:
    """Whether a result row failed because the verifier wrote no usable reward."""
    warnings = row.get("warnings")
    return isinstance(warnings, list) and any(
        isinstance(w, str) and w.startswith(VERIFIER_SCORED_ZERO) for w in warnings
    )


ERROR_CATEGORIES = frozenset(
    {
        INSTALL_FAILED,
        PIPE_CLOSED,
        ACP_ERROR,
        IDLE_TIMEOUT,
        INFRA_ERROR,
        SANDBOX_SETUP,
        KEPT_SERVICE_FREEZER,
        RUNTIME_SEALING,
        GUARD_TIMEOUT,
        PHASE_TIMEOUT,
        INVALID_PROVIDER_RESPONSE,
        PROVIDER_AUTH,
        PROVIDER_RATE_LIMIT,
        PROVIDER_REJECTED,
        TIMED_OUT,
        API_ERROR,
        SUSPECTED_API_ERROR,
        AGENT_INTEGRATION,
        USAGE_LIMIT,
        UNSUPPORTED_TASK_FEATURE,
        TASK_REFUSED,
        INTEGRITY_UNAVAILABLE,
        RESTRICTED_MODEL_REFUSED,
        IMAGE_BUILD,
        REGISTRY_AUTH,
        TASK_CONFIG,
        SCRIPT_BACKEND,
        DISK_FULL,
        TRIAL_BUDGET,
        OTHER_ERROR,
    }
)
#: For each of ERROR_CATEGORIES, whether a trial keeps its verifier's reward
#: when that category is the ending its agent's turn recorded (True), or is
#: unscored under it whatever the verifier gave (False). A resume reads it for
#: a trial whose later step failed after that ending
#: (:func:`benchflow._utils.result_paths.kept_ending_is_final`), so it decides
#: as for the same trial with nothing failing after the turn. Every category
#: is listed: tests/test_phase_timeout.py fails on one left out, and checks
#: the endings a turn records against what the rollout writes for them.
ENDING_KEEPS_REWARD: dict[str, bool] = {
    # The rollout grades the workspace the turn left: the agent's time limit
    # (the host deadline's stop and a script at its limit among them), the
    # idle watchdog, the trial budget, a model refusal and an output-cap
    # ending (the only ACP errors a turn records as its ending), and an
    # agent-phase timeout whose text names no cause.
    TIMED_OUT: True,
    IDLE_TIMEOUT: True,
    TRIAL_BUDGET: True,
    ACP_ERROR: True,
    OTHER_ERROR: True,
    # The rollout withholds the reward of a turn that ended this way
    # (``Rollout._build_result``): an agent that did nothing or ran on another
    # agent's tools, a provider error or stall, a zero-signal ending.
    AGENT_INTEGRATION: False,
    API_ERROR: False,
    SUSPECTED_API_ERROR: False,
    # Reporting categories: a resume reads the category the error gets
    # without them (retry_category), as retry does. These entries are for one
    # with no error to read.
    KEPT_SERVICE_FREEZER: False,
    RUNTIME_SEALING: False,
    GUARD_TIMEOUT: False,
    INVALID_PROVIDER_RESPONSE: False,
    # Never an ending the turn records: each ends the trial before the turn,
    # raises out of it or replaces no ending, and leaves no reward.
    INSTALL_FAILED: False,
    PIPE_CLOSED: False,
    INFRA_ERROR: False,
    SANDBOX_SETUP: False,
    PHASE_TIMEOUT: False,
    PROVIDER_AUTH: False,
    PROVIDER_RATE_LIMIT: False,
    PROVIDER_REJECTED: False,
    USAGE_LIMIT: False,
    UNSUPPORTED_TASK_FEATURE: False,
    TASK_REFUSED: False,
    INTEGRITY_UNAVAILABLE: False,
    RESTRICTED_MODEL_REFUSED: False,
    IMAGE_BUILD: False,
    REGISTRY_AUTH: False,
    TASK_CONFIG: False,
    SCRIPT_BACKEND: False,
    DISK_FULL: False,
}
VERIFIER_ERROR_CATEGORIES = frozenset(
    {
        VERIFIER_FAILED,
        VERIFIER_INFRA,
        VERIFIER_TIMEOUT,
        VERIFIER_DEP_INSTALL,
        VERIFIER_REWARD_OUT_OF_RANGE,
        VERIFIER_NETWORK_REFUSED,
        VERIFIER_LAUNCH_REFUSED,
        VERIFIER_TOOLS_REFUSED,
        VERIFIER_NETWORK_UNHELD,
        NETWORK_POLICY_BREACHED,
        VERIFIER_OTHER,
        DISK_FULL,
        INFRA_ERROR,  # automatic scoring infrastructure errors
    }
)

# Canonical dependency-install markers shared by verifier stdout scanning and
# verifier-error classification. Keep these lower-case; the helper below
# performs case-insensitive matching.
VERIFIER_DEP_INSTALL_MARKERS: tuple[str, ...] = (
    "dependency install failed",
    "failed to download `",
    "failed to fetch:",
    "error sending request for url",
    "failed to lookup address information",
    "no solution found",
    "could not find a version",
    "resolution impossible",
)

ScoreOutcome = Literal["passed", "failed", "errored", "verifier_errored"]
ResultOutcome = Literal["passed", "failed", "errored", "verifier_errored", "unscored"]

# Outcome assessment for results whose execution and verdict are separate
# (embodied trials: a completed physical run is scored only after a reviewer
# has assessed its recorded evidence). Only an assessed result carries a score.
AssessmentStatus = Literal["pending", "verified", "failed", "unassessable"]
ASSESSMENT_STATUSES: frozenset[str] = frozenset(
    {"pending", "verified", "failed", "unassessable"}
)
ASSESSED_STATUSES: frozenset[str] = frozenset({"verified", "failed"})


def assessment_status(result: Mapping[str, Any]) -> str | None:
    """The result's outcome-assessment status, or None when it declares none.

    ``assessment`` may be a status string or a mapping with ``status``. A
    legacy row with ``status: "awaiting_assessment"`` (an older physical-trial
    manifest) is pending. An unrecognised value is reported as
    ``"unassessable"`` so it can never unlock a score.
    """
    assessment = result.get("assessment")
    if assessment is None:
        return "pending" if result.get("status") == "awaiting_assessment" else None
    status = assessment.get("status") if isinstance(assessment, Mapping) else assessment
    # A list or mapping here is malformed, not a reason to crash a summary.
    if isinstance(status, str) and status in ASSESSMENT_STATUSES:
        return status
    return "unassessable"


def assessment_withholds_score(result: Mapping[str, Any]) -> bool:
    """True when a declared assessment is not complete (pending/unassessable).

    Such a result is unscored: its reward is ignored, it can never count as
    passed, and it stays out of reward means, whatever else it carries.
    """
    status = assessment_status(result)
    return status is not None and status not in ASSESSED_STATUSES


def extract_reward(result: Mapping[str, Any]) -> float | None:
    """Extract the reward value from a result dict, or None if absent.

    A result whose declared assessment is pending or unassessable has no
    reward, even if a stale or agent-derived one is present.
    """
    if assessment_withholds_score(result):
        return None
    if result.get("scoring") is not None:
        from benchflow.review.outcome import scoring_from_result

        try:
            scoring = scoring_from_result(result)
        except ValueError:
            return None
        if scoring is None or scoring.status != "complete":
            return None
        rewards = scoring.numeric_rewards()
        assert rewards is not None
        return rewards["reward"]
    rewards = result.get("rewards")
    if not isinstance(rewards, dict):
        return None
    return finite_reward(rewards.get("reward"))


#: Categories that name a cause and its remedy for reports only. Retry and
#: resume decide on the category the same error gets without them.
REPORTING_CATEGORIES = frozenset(
    {KEPT_SERVICE_FREEZER, RUNTIME_SEALING, GUARD_TIMEOUT, INVALID_PROVIDER_RESPONSE}
)
#: An invalid provider response keeps the error it replaced after this.
ORIGINAL_ERROR = "\noriginal error: "
#: A model request that got no response when the agent's deadline ended: a
#: transient provider error, so it is retried and resumed like one.
PROVIDER_STALL = "provider api error [provider_stall/transient]"


# The agent's word that the model's answer ran past the output cap: Claude
# Code's "Claude's response exceeded the 32000 output token maximum", agy's
# "... exceeded the output token limit".
_OUTPUT_CAP_RE = re.compile(
    r"exceeded the (?:[\d,]+ )?output[ -]token (?:maximum|limit)", re.IGNORECASE
)


def is_output_cap_error(error: str | None) -> bool:
    """Whether *error* says the model's answer ran past the output cap: the
    model's own ending under the run's cap, never a failure to retry."""
    return bool(error and _OUTPUT_CAP_RE.search(error))


def classify_error(error: str | None) -> str | None:
    """Classify an error string into a category, or None if no error."""
    if not error:
        return None
    lower = error.lower()
    if lower.startswith("keptservicefreezerunavailable:"):
        return KEPT_SERVICE_FREEZER
    if lower.startswith("invalid provider response"):
        return INVALID_PROVIDER_RESPONSE
    if "benchflow could not prepare its protected runtime" in lower:
        return RUNTIME_SEALING
    if "sandboxdaemonguarderror:" in lower and (
        "exec status 124" in lower
        or "timed out" in lower
        or "guard did not report" in lower
    ):
        return GUARD_TIMEOUT
    return _classify_error(error)


def retry_category(error: str | None, category: str | None) -> str | None:
    """The category retry and resume decide on: a reporting category is
    replaced by the one its error (the original error, if it was replaced)
    gets without the reporting rules."""
    if category not in REPORTING_CATEGORIES or not error:
        return category
    return _classify_error(error.partition(ORIGINAL_ERROR)[2] or error)


def _classify_error(error: str) -> str | None:
    lower = error.lower()
    # First: main stopped right after its release (rollout._setup); the
    # output it quotes may hold any other marker.
    if _MAIN_STOPPED in lower:
        return SANDBOX_SETUP
    # First of all: a runtime refusal lists each feature with a free-text
    # reason ("... timed out", "install failed" can appear there), and none
    # of the markers below may claim it.
    head = lower.lstrip()
    head = head.removeprefix(_UNSUPPORTED_TASK_FEATURE_CLASS)
    if head.startswith(_UNSUPPORTED_TASK_FEATURE_MARKER):
        return UNSUPPORTED_TASK_FEATURE
    if head.removeprefix(_TASK_REFUSED_CLASS).startswith(TASK_REFUSED_HEADER):
        return TASK_REFUSED
    if head.removeprefix("integrityunavailableerror: ").startswith(
        INTEGRITY_UNAVAILABLE_HEADER
    ):
        return INTEGRITY_UNAVAILABLE
    if (
        head.removeprefix("servicecovererror: ").startswith(HOLD_REFUSAL_HEAD.lower())
        and HOLD_WITHOUT_BFX.lower() in head
    ):
        return INTEGRITY_UNAVAILABLE
    refused = head
    for prefix in _RESTRICTED_MODEL_CLASSES:
        refused = refused.removeprefix(prefix)
    if refused.startswith("refused ") and "with web access restricted" in refused[:300]:
        return RESTRICTED_MODEL_REFUSED
    if head.startswith(_DISK_FULL_HEADS) or head.startswith(DISK_FULL_MARKER):
        return DISK_FULL
    if head.removeprefix(_TRIAL_BUDGET_CLASS).startswith(_TRIAL_BUDGET_HEADER):
        return TRIAL_BUDGET
    if head.startswith(_TASK_CONFIG_CLASSES):
        return TASK_CONFIG
    if (
        head.removeprefix("runtimeerror: ")
        .removeprefix(_EGRESS_FIREWALL_HEADER)
        .startswith(_HELPER_RULES_FAILED_HEADER)
    ):
        return SANDBOX_SETUP
    if head.startswith(_SCRIPT_BACKEND_CLASS):
        return SCRIPT_BACKEND
    built = lower.lstrip().removeprefix("sandbox startup failed: ")
    if built.removeprefix(_REGISTRY_AUTH_CLASS).startswith(REGISTRY_AUTH_HEADER):
        return REGISTRY_AUTH
    if built.removeprefix(_IMAGE_BUILD_CLASS).startswith(IMAGE_BUILD_HEADER):
        return IMAGE_BUILD
    # Its detail may quote any other marker ("timed out" among them).
    if lower.startswith(PHASE_TIMEOUT_HEADER):
        return PHASE_TIMEOUT
    if lower.startswith(CLEANUP_FAILED_HEADER):
        return INFRA_ERROR
    # A refused model key leads the error it ends (rollout._usage
    # PROVIDER_REFUSED_KEY): before the agent's own wrapping of it.
    if lower.startswith("the model provider refused the key"):
        return PROVIDER_AUTH
    # First: the evidence quoted after it may contain any other marker.
    if lower.startswith("agent integration failure"):
        return AGENT_INTEGRATION
    if lower.startswith("usage limit reached"):
        return USAGE_LIMIT
    from benchflow.agents.usage_limits import is_usage_limit_text

    if is_usage_limit_text(error):
        # An agent's own words ("You've hit your weekly limit · resets ..."),
        # possibly wrapped in "ACP error -32603: Internal error:".
        return USAGE_LIMIT
    if "agent idle for" in lower:
        return IDLE_TIMEOUT
    if "install failed" in lower:
        return INSTALL_FAILED
    if "closed stdout" in lower or lower.startswith(("pty ", "daytonaptyprocess:")):
        # The agent's pipe ended: a local or SSH process closed stdout, or the
        # Daytona PTY closed ("PTY closed by the peer: ...") or stayed silent
        # ("PTY readline timeout"). The transport's diagnostic says the same.
        return PIPE_CLOSED
    # Order matters: "suspected provider api error" contains "provider api
    # error", so the heuristic marker must be checked first.
    if "suspected provider api error" in lower:
        return SUSPECTED_API_ERROR
    if "provider api error" in lower:
        return API_ERROR
    # A native-harness CLI error (benchflow.native_harness) is the same kind
    # of failure as an ACP adapter's error response: the agent reported a
    # failed turn, or died mid-turn. One category keeps the two harnesses'
    # outcomes comparable.
    if (
        "acp error" in lower
        or "native harness error" in lower
        or "session-factory agent error" in lower
        or "was rejected as invalid" in lower
    ):
        if any(m in lower for m in _PROVIDER_AUTH_MARKERS):
            return PROVIDER_AUTH
        if any(m in lower for m in _PROVIDER_RATE_LIMIT_MARKERS):
            return PROVIDER_RATE_LIMIT
        if any(m in lower for m in _PROVIDER_UNAVAILABLE_MARKERS):
            return INFRA_ERROR
        if any(m in lower for m in _PROVIDER_REJECTED_MARKERS):
            return PROVIDER_REJECTED
        return ACP_ERROR
    if (
        "sandbox startup" in lower
        or "sandbox creation" in lower
        # The agent's egress firewall could not go in, so the agent was
        # never started: the sandbox's setup, not the agent's turn.
        or "failed to enforce sandbox-user egress firewall" in lower
        or _looks_like_docker_registry_metadata_error(lower)
    ):
        return SANDBOX_SETUP
    if "prompt exceeded wall-clock budget" in lower:
        return TIMED_OUT
    if _looks_like_infra_error(lower):
        return INFRA_ERROR
    if "timed out" in lower:
        return TIMED_OUT
    return OTHER_ERROR


# Sandbox startup failures that another attempt cannot fix: the task's build
# context lacks a path the Dockerfile copies. Daytona's SDK checks the context
# locally ("Path does not exist: <path>"); BuildKit reports a missing COPY
# source as a cache-key checksum miss ending in '"<path>": not found'. And a
# Docker daemon that is not running (rollout/_setup.py names it) is still not
# running seconds later.
#: rollout._setup.MAIN_STOPPED_HEADER, lower case.
_MAIN_STOPPED = "sandbox startup failed: main stopped right after its release"

_UNRECOVERABLE_STARTUP_RES = (
    # main's image ENTRYPOINT exited right after its release
    # (rollout._setup.main_stopped_error): the image does it again.
    re.compile(re.escape(_MAIN_STOPPED)),
    re.compile(r"path does not exist: "),
    # test.sh needs a command the verifier's PATH does not have, read before
    # the agent's turn from the task and its image (task/test_sh_preflight).
    re.compile(r"sandbox startup refused: test\.sh needs `"),
    # A branch child with no preflight verdict to carry (task/test_sh_preflight).
    re.compile(
        r"sandbox startup refused: no test\.sh preflight verdict for this branch child"
    ),
    # The image cannot keep the agent from Daytona's root daemon.
    re.compile(
        r"agent user could not be kept away from daytona.s root toolbox daemon: (?:the image has no iptables and no package manager|the image has ipv6 but no ip6tables)"
    ),
    # The image hands the agent user the firewall that refuses the cloud
    # metadata endpoints (lockdown.CloudMetadataPowerError).
    re.compile(r"the agent user '[^']*' can change the firewall through "),
    # The cloud metadata block's delegate inventory could not disarm what it
    # found, or read file capabilities, because the image has no machine
    # build, C library or tar for BenchFlow's own Python (lockdown):
    # another attempt meets the same image. A failed download or
    # exec stays retryable.
    re.compile(
        r"benchflow's own python could not be had to disarm them \((?:the image's "
        r"machine \([^)]*\) or c library \([^)]*\) has no build|the image has no "
        r"tar to unpack)"
    ),
    # its start refusals, decided by the task's files and the run's
    # settings, which another attempt meets again: a
    # network policy with a way around it on a compose service, a compose
    # power without the opt-out, main sharing the host's network through
    # another service, and an override that would leave main holding
    # NET_ADMIN. A helper that failed to build or a netns probe that could not
    # be read stays retryable.
    re.compile(
        r"sandbox startup refused: the task's network policy \([^)]*\) holds every "
        r"service"
    ),
    re.compile(
        r"sandbox startup refused: the task's compose (?:file gives main|service "
        r"'[^']*' holds) "
    ),
    re.compile(
        r"sandbox startup refused: main joins the network namespace of service "
    ),
    # A held service's mounts land on BenchFlow's bfx, or one inside another
    # (sandbox._held_mounts): the task's files and image say so.
    re.compile(
        r"sandbox startup refused: (?:in service '[^']*', (?:the mount at |"
        r"/\.bfx(?:/bfx)? is not )|\S+ has mounts at or beneath /\.bfx)"
    ),
    re.compile(
        r"sandbox startup refused: the task's network policy \([^)]*\) needs "
        r"benchflow's helper container to add main's rules from outside it; "
        r"(?:benchflow_metadata_helper=0|benchflow_metadata_main_net_admin=1) "
    ),
    # The compose preflight's host-access refusals (task.compose_env): the
    # task's files ask for this machine, and only an operator's opt-in (on a
    # cloud VM, two) changes that.
    re.compile(r"a task's compose files may reach only files in the task's folder"),
    re.compile(
        r"is set, but this machine is a cloud vm \(its metadata server answers\)"
    ),
    # An allowlist task's compose services have a route out of the sandbox
    # (egress_denylist.TaskServiceEgressError): the task's compose file says so.
    re.compile(
        r"sandbox startup refused: network_mode='allowlist' needs the task's "
        r"services kept inside the sandbox"
    ),
    # The image lets another user change a library root's steps load
    # (lockdown.LoaderCustodyError).
    re.compile(
        r"sandbox startup refused: (?:in the task's image, |benchflow could not "
        r"seal its protected runtime: )the system loader "
    ),
    # The task's compose file puts main on the host's network, so the block
    # cannot go in, and the run did not opt out.
    re.compile(
        r"cloud metadata endpoints open to it \(the block is not_installed: "
        r"main (?:shares|may share) the host's network"
    ),
    re.compile(
        r"sandbox startup refused: the restricted agent launch could not be verified: "
    ),
    # A sandbox its caller started before the run named its agent, whose
    # main's image ENTRYPOINT ran outside the task's network policy:
    # the same sandbox refuses again.
    re.compile(
        r"sandbox startup refused: this sandbox was started before the run named "
        r"its agent"
    ),
    # R1: main was not quiet when a model agent was about to start
    # under the task's network policy (task processes still ran there), or
    # its processes could not be read; the task's image does the same again.
    re.compile(
        r"sandbox startup refused: main must be quiet when a model agent starts "
        r"under the task's network policy"
    ),
    # PID 1 of the task's image is the sandbox user's on a host whose Yama
    # lets the user's processes trace it (sandbox/pid1_ptrace.py).
    re.compile(
        r"sandbox startup refused: pid 1 of the task's image runs as the sandbox "
        r"user '[^']*', and this host's kernel"
    ),
    re.compile(r'failed to calculate checksum of ref \S+ "[^"]+": not found'),
    # The Daytona API rejected the key at create (sandbox/daytona_start).
    re.compile(r"daytona rejected daytona_api_key \(http 40[13]\)"),
    re.compile(r"docker daemon unreachable: "),
    re.compile(r"remote docker host unreachable: "),
    re.compile(r"remote docker host lacks resources: "),
    re.compile(r"remote docker host refuses this task: "),
)


def is_unrecoverable_startup_error(error: str | None) -> bool:
    """True for a sandbox startup failure that a retry would only repeat."""
    if not error:
        return False
    lower = error.lower()
    return any(pattern.search(lower) for pattern in _UNRECOVERABLE_STARTUP_RES)


def api_error_is_transient(error: str | None) -> bool:
    """True when an api_error string carries the transient marker.

    Provider-api-error strings are formatted by the rollout classifier as
    ``provider api error [<subcategory>/transient] ...`` or ``[.../permanent]``
    — transient (rate limit, 5xx) is retryable, permanent (auth, quota,
    model-not-found, rejected request) is not.
    """
    return bool(error) and "/transient]" in error


def _looks_like_infra_error(error: str) -> bool:
    return any(
        marker in error
        for marker in (
            "connection lost",
            "connection reset",
            "connection refused",
            "broken pipe",
            # Stamped by TransientSandboxTransportError at the sandbox-SDK
            # boundary, where the vendor exception type is still available to
            # judge. One marker covers every provider call — exec, upload,
            # download, stat — instead of one entry per vendor message
            # prefix, which would be endless and silently incomplete.
            TRANSIENT_SANDBOX_TRANSPORT_MARKER,
            # Predates the marker above and is kept for strings rebuilt
            # outside that boundary (e.g. a verifier error re-raised as text).
            "failed to get session command",
            "failed to execute session command",
            "command timed out after",
            "sandbox not found",
            # Daytona stopped the sandbox (sandbox/daytona_pty names the
            # inactivity stop); the SDK's error code, in lower case.
            "sandbox_not_running",
            "workspace not found",
            "api connection",
            "api timeout",
            "temporarily unavailable",
            "rollout exceeded host hard deadline",
        )
    )


def _looks_like_docker_registry_metadata_error(error: str) -> bool:
    if "docker compose command failed" not in error:
        return False
    return (
        "failed to resolve source metadata" in error
        or "failed to do request: head" in error
        or "deadlineexceeded" in error
    )


# How the rollout records the plugin guard's verdict that a file it refused
# is not the image's ((g2); ``rollout/_setup.py``): a 0 that names it.
# Matched at the start.
PLUGIN_GUARD_REJECTED = "plugin guard rejected: "
# ... and the pristine re-judgment's finding that the guard rejects or fails
# on the image's own files too (R): not the agent's, so not scored.
PLUGIN_GUARD_UNSCORED = "plugin guard unscored: "


# How the rollout records a PluginGuardLoadError (``rollout/_setup.py``: the
# exception's class leads), optionally behind the recovery contract's
# ``[solver-preserved]`` tag (``rollout._verifier_recovery.PRESERVED_SOLVER``).
# "ValueError: " is how a rubric-reviewed trial's scoring block keeps the
# verifier error its review refused (review/automatic.py).
_PLUGIN_GUARD_ERROR_RE = re.compile(
    r"^(?:\[solver-preserved\] )?(?:ValueError: )?"
    r"verifier crashed: PluginGuardLoadError: "
)


# The rollout's own infrastructure wrappers (``rollout/_setup.py``'s
# ``verifier_wedge:``, ``rollout/_verifier_recovery.py``'s recovery outcomes),
# matched at the start of the lower-cased error only.
_APP_INFRA_WRAPPER_RE = re.compile(
    r"^(?:\[solver-preserved\] )?(?:verifier crashed: (?:[a-z_][\w.]*: )?)?"
    r"(?:verifier_wedge:|verifier recovery )"
)
# The rollout's own wrapper of a verifier-only re-run that timed out again
# , at the start only, like the wrappers above.
_RECOVERY_TIMED_OUT_RE = re.compile(
    r"^(?:\[solver-preserved\] )?verifier recovery failed: verifier timed out"
)
# A plugin guard marker read that failed before any verdict was read
# (``task/verifier_core.py``): the sandbox's failure, not the guard's verdict
# (V2-R1-A-2). Matched at the start only, like the guard's own errors.
# Trials saved before the guard's neutral name call it _benchflow_guard_<hex>.
_PLUGIN_GUARD_MARKERS_UNREAD_RE = re.compile(
    r"^(?:\[solver-preserved\] )?verifier crashed: "
    r"(?:PluginGuardMarkersUnreadableError: |VerifierInfrastructureError: the "
    r"pytest plugin guard _(?:runtime|benchflow)_guard_[0-9a-f]+'s markers could "
    r"not be read )"
)
# BenchFlow's protected verifier runtime that a separate verifier
# sandbox could not build from PyPI before test.sh ran
# (``sandbox/_verifier_runtime.py``): the network's failure, retried, never a
# refusal that counts against the agent (V2-R1-B-1). Matched at the start only.
_PINNED_RELEASE_UNAVAILABLE_RE = re.compile(
    r"^(?:\[solver-preserved\] )?verifier crashed: RuntimeUnavailable: "
)


def plugin_guard_error_message(verifier_error: str | None) -> str | None:
    """The plugin guard's own message when ``verifier_error`` is its error.

    None for any other verifier error. Matched only at the start: the message
    carries text the agent chose (a planted dist-info name or path, or the
    error from inspecting a file it planted), so no marker inside it may decide
    what kind of error this is (V2-R1-A-1).
    """
    if not verifier_error:
        return None
    match = _PLUGIN_GUARD_ERROR_RE.match(verifier_error)
    return verifier_error[match.end() :] if match else None


# How a refusal opens the guard's message (``task/verifier_core.py``). The
# guard's name is hardening's, so no agent-chosen text can make an error one.
# A pytest stopped while the guard was still checking plugins counts too: the
# agent can bring that about (a FIFO it left as plugin metadata, under
# test.sh's own timeout), so it must not raise a score either (V2-R1-B-1).
# Trials saved by older releases name the guard _benchflow_guard_<hex>.
_GUARD_REFUSAL_RE = re.compile(
    r"the pytest plugin guard _(?:runtime|benchflow)_guard_[0-9a-f]+ refused a "
    r"pytest plugin it could not trust"
    r"|pytest stopped while the plugin guard _(?:runtime|benchflow)_guard_[0-9a-f]+ "
    r"was still checking pytest plugins"
)


def is_guard_refusal(verifier_error: str | None) -> bool:
    """Whether *verifier_error* is a plugin guard refusal (or a stopped check)."""
    message = plugin_guard_error_message(verifier_error)
    return message is not None and _GUARD_REFUSAL_RE.match(message) is not None


def reward_less_verdict(verifier_error: str | None) -> str | None:
    """The one answer, for a trial whose verifier left no reward, to whether it
    counts: ``"refused"`` is a failure in every score (the plugin guard
    refused, or the final verify left no usable reward file: evidence the
    agent or the task controls); ``"unscored"`` is any other verifier error
    (BenchFlow's or its sandbox's own failure, its unwritable output
    among them), out of ``score_excl_errors``; None with no verifier error.
    summary.json's counts, ``benchflow.score.v1``, the job's metrics, the CLI
    line and ``bench explain`` all take it from here, so none can disagree.
    """
    if not verifier_error:
        return None
    if is_guard_refusal(verifier_error) or is_unusable_reward(verifier_error):
        return "refused"
    return "unscored"


def refusal_kind(verifier_error: str | None) -> str | None:
    """Which refusal a refused verifier error is (:func:`reward_less_verdict`):
    ``"guard"`` (the plugin guard refused) or ``"unusable"`` (no usable
    reward file); None when it is not refused. summary.json's two counts
    split the refusals by it."""
    if reward_less_verdict(verifier_error) != "refused":
        return None
    return "guard" if is_guard_refusal(verifier_error) else "unusable"


def count_unusable_rewards(results: Iterable[Mapping[str, Any]]) -> int:
    """Verifier-errored trials whose final verify left no usable reward
    (:data:`NO_USABLE_REWARD`), counted like :func:`count_guard_refusals`."""
    return sum(counted_verifier_failure(r) for r in results)


def count_guard_refusals(results: Iterable[Mapping[str, Any]]) -> int:
    """Verifier-errored trials whose verifier error is a plugin guard refusal.

    Only those the score outcome puts in ``verifier_errored``, as
    ``BenchmarkMetrics.score_excl_errors`` counts them: a trial whose agent
    errored is excluded as errored, refusal or not (V2-R1-A-5).
    """
    return sum(
        1
        for r in results
        if refusal_kind(r.get("verifier_error")) == "guard"
        and classify_score_outcome(r) == "verifier_errored"
    )


def classify_verifier_error(verifier_error: str | None) -> str | None:
    """Classify a verifier error string, or None if no error."""
    if not verifier_error:
        return None
    # A recovery-eligible task keeps its solver's work under the same ending,
    # tagged (rollout._verifier_recovery.PRESERVED_SOLVER): the category is
    # the ending's either way.
    ending = verifier_error.removeprefix("[solver-preserved] ")
    if ending.startswith(PROVENANCE_CHECK_FAILED):
        return VERIFIER_INFRA
    if ending.startswith(INTEGRITY_UNAVAILABLE_VERIFIER):
        # BenchFlow could not check the reward's provenance. Never retried.
        return INTEGRITY_UNAVAILABLE
    if ending.startswith(OUTPUTS_HELD_HEAD):
        # The agent's processes held the output folder: the verifier's
        # failure, before any phrase in the detail (sandbox stderr naming the
        # agent's own files) can read as infrastructure.
        return VERIFIER_FAILED
    if ending.startswith(_NETWORK_POLICY_BREACHED_HEAD):
        # BenchFlow's own words: its rules no longer held. Never retried.
        return NETWORK_POLICY_BREACHED
    if ending.startswith(_NETWORK_POLICY_UNPROVEN_HEAD):
        # BenchFlow could not check its rules again: its infrastructure.
        return VERIFIER_INFRA
    if ending.startswith(_VERIFIER_NETWORK_REFUSED_HEAD):
        return VERIFIER_NETWORK_REFUSED
    if ending.startswith(_VERIFIER_LAUNCH_REFUSED_HEAD):
        # BenchFlow refused to run test.sh unheld: deterministic, not retried.
        return VERIFIER_LAUNCH_REFUSED
    if ending.startswith(_VERIFIER_TOOLS_REFUSED_HEAD):
        # Hardening refused test.sh's tools: decided by the image and the
        # task, so deterministic and never retried, and never a crash.
        return VERIFIER_TOOLS_REFUSED
    if ending.startswith(_VERIFIER_NETWORK_UNHELD_HEAD):
        # The verifier's network could not be held, so test.sh did not run.
        return VERIFIER_NETWORK_UNHELD
    if reward_less_verdict(verifier_error) == "refused":
        # A plugin guard refusal or no usable reward file (BenchFlow's own
        # wording; the reason after it names files, not text the agent
        # chose): the verifier's failure, never infrastructure, never retried.
        return VERIFIER_FAILED
    if ending.startswith((PLUGIN_GUARD_REJECTED, PLUGIN_GUARD_UNSCORED)):
        # The guard's verdicts, its record's or the pristine image's: never
        # infrastructure, never retried ((g2)).
        return VERIFIER_FAILED
    if ending.startswith("verifier crashed: AddTestsDirError:"):
        return VERIFIER_INFRA
    if is_output_unwritable(verifier_error):
        # BenchFlow's file, not the task's verifier.
        return VERIFIER_INFRA
    if plugin_guard_error_message(verifier_error) is not None:
        # The guard decided, deterministically, from what the sandbox holds:
        # never infrastructure, whatever words a refused path contains.
        return VERIFIER_FAILED
    if _PLUGIN_GUARD_MARKERS_UNREAD_RE.match(verifier_error):
        return VERIFIER_INFRA
    if _PINNED_RELEASE_UNAVAILABLE_RE.match(verifier_error):
        return VERIFIER_INFRA
    lower = verifier_error.lower()
    if lower.startswith("separate verifier "):
        # The verifier sandbox never received the agent's outputs (or never
        # started): nothing was assessed.
        return VERIFIER_INFRA
    # A reward out of range is the task's verdict even when a recovery
    # verifier wrote it ("verifier recovery failed: reward out of range: ..."),
    # so it is named before the recovery marker below: blaming infrastructure
    # would also send it back through recovery on resume.
    if REWARD_OUT_OF_RANGE in lower:
        return VERIFIER_REWARD_OUT_OF_RANGE
    if _RECOVERY_TIMED_OUT_RE.match(lower):
        # The one verifier-only re-run of a timed-out verifier timed out
        # again: the task's verifier_timeout, not the sandbox's.
        return VERIFIER_TIMEOUT
    if _APP_INFRA_WRAPPER_RE.match(lower):
        # Only the rollout's own wrappers, at the start: a phrase inside an
        # error's detail may be text the agent chose.
        return VERIFIER_INFRA
    if "verifier crashed" in verifier_error:
        if DISK_FULL_MARKER in lower:
            # The host's disk, not the task's verifier (benchflow._utils.disk_space).
            return DISK_FULL
        if contains_verifier_dep_install_marker(lower):
            return VERIFIER_DEP_INSTALL
        if _looks_like_verifier_infra_error(lower):
            return VERIFIER_INFRA
        return VERIFIER_FAILED
    if "verifier timed out" in verifier_error:
        return VERIFIER_TIMEOUT
    return VERIFIER_OTHER


def contains_verifier_dep_install_marker(text: str) -> bool:
    """Detect verifier dependency installation failures."""
    lower = text.lower()
    return any(marker in lower for marker in VERIFIER_DEP_INSTALL_MARKERS)


def _looks_like_verifier_infra_error(error: str) -> bool:
    # Verifier execution uses the same sandbox transport as agent execution.
    # Preserve retry parity for transport failures such as Daytona losing its
    # session command between execution phases.
    return _looks_like_infra_error(error) or any(
        marker in error
        for marker in (
            "failed to add tests directory",
            "failed to download verifier directory",
            "failed to download llm-judge input",
            "verifier setup failed",
        )
    )


def classify_result(
    *,
    reward: float | None,
    error: str | None,
    verifier_error: str | None,
) -> ScoreOutcome:
    """Classify a single result into exactly one score bucket.

    Returns one of ``"passed"``, ``"failed"``, ``"errored"``,
    ``"verifier_errored"``. The buckets are disjoint and exhaustive, so
    ``passed + failed + errored + verifier_errored == total`` holds
    structurally for any set of results.

    Precedence:

    1. A result with a reward is ``"passed"`` (reward == 1.0) or
       ``"failed"`` (any other reward) — an explicit reward always wins,
       even when an ``error`` string is also present (e.g. a warning).
    2. An unusable verifier grade counts as a verifier failure.
       Otherwise, with no reward, an agent ``error`` makes it ``"errored"``.
    3. With no reward and no agent error, a ``verifier_error`` makes it
       ``"verifier_errored"``. ``errored`` therefore takes precedence over
       ``verifier_errored`` when both errors are present.
    4. With no reward and no error of either kind, the result is
       ``"errored"`` — a terminal result must land in some bucket, and an
       absent reward with no recorded cause is still a failure to produce
       a verdict.
    """
    if reward is not None:
        return "passed" if reward == 1.0 else "failed"
    if is_unusable_reward(verifier_error):
        # On the final attempt an unusable grade counts even alongside an agent error.
        return "verifier_errored"
    if verifier_status(None, verifier_error) == "infra_refused":
        return "verifier_errored"
    if error:
        return "errored"
    if verifier_error:
        return "verifier_errored"
    return "errored"


def classify_score_outcome(result: Mapping[str, Any]) -> ScoreOutcome:
    """Classify a persisted result for score/invariant accounting.

    Integrated review uses its explicit gate verdict. Legacy results keep
    reward/agent-error precedence. Malformed or incomplete scoring is never a
    capability failure or an accidental pass from a stale reward. A pending or
    unassessable assessment has no reward, so it lands with the other
    no-verdict results (never ``passed``, outside ``score_excl_errors``).
    """
    if result.get("scoring") is not None and not assessment_withholds_score(result):
        from benchflow.review.outcome import scoring_from_result

        try:
            scoring = scoring_from_result(result)
        except ValueError:
            scoring = None
        if scoring is not None and scoring.status == "complete":
            return "passed" if scoring.passed else "failed"
        if is_unusable_reward(result.get("verifier_error")):
            return "verifier_errored"
        return "errored" if result.get("error") else "verifier_errored"
    return classify_result(
        reward=extract_reward(result),
        error=result.get("error"),
        verifier_error=result.get("verifier_error"),
    )


def classify_result_dict(result: Mapping[str, Any]) -> ScoreOutcome:
    """Backward-compatible alias for score/invariant accounting."""
    return classify_score_outcome(result)


def classify_audit_outcome(result: Mapping[str, Any]) -> ResultOutcome:
    """Classify a result for audit/reporting evidence.

    Audit summaries intentionally surface verifier evidence first. A task with
    ``verifier_error`` is counted as ``verifier_errored`` even if an agent
    error or stale reward is also present, because result auditors need the
    verifier failure to be visible instead of hidden behind the score bucket.
    """
    if result.get("verifier_error"):
        return "verifier_errored"
    if result.get("scoring") is not None and not assessment_withholds_score(result):
        return classify_score_outcome(result)
    reward = extract_reward(result)
    if reward == 1.0:
        return "passed"
    if reward is not None:
        return "failed"
    if result.get("error"):
        return "errored"
    return "unscored"


def classify_result_outcome(result: Mapping[str, Any]) -> ResultOutcome:
    """Backward-compatible alias for audit/reporting outcome accounting."""
    return classify_audit_outcome(result)


def _empty_counts(*, include_unscored: bool) -> dict[str, int]:
    counts = {
        "passed": 0,
        "failed": 0,
        "errored": 0,
        "verifier_errored": 0,
    }
    if include_unscored:
        counts["unscored"] = 0
    return counts


def counted_verifier_failure(result: Mapping[str, Any]) -> bool:
    """Whether the final verifier ending contributes a failure without a numeric grade."""
    return (
        is_unusable_reward(result.get("verifier_error"))
        and classify_score_outcome(result) == "verifier_errored"
    )


def task_verifier_failure(result: Mapping[str, Any]) -> bool:
    """A missing grade which fails the score and signals a task error to the CLI."""
    return counted_verifier_failure(result) and not solution_refused(
        result.get("verifier_error")
    )


def counted_score_outcome(result: Mapping[str, Any]) -> ScoreOutcome:
    """The score bucket for totals, including a missing verifier grade as a failure."""
    if counted_verifier_failure(result):
        return "failed"
    return classify_score_outcome(result)


def count_score_outcomes(results: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Count score buckets with reward/agent-error precedence."""
    counts = _empty_counts(include_unscored=False)
    for result in results:
        counts[counted_score_outcome(result)] += 1
    return counts


def count_audit_outcomes(results: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Count audit buckets with verifier-evidence precedence."""
    counts = _empty_counts(include_unscored=True)
    for result in results:
        counts[classify_audit_outcome(result)] += 1
    return counts


def count_result_outcomes(results: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Backward-compatible alias for audit/reporting outcome accounting."""
    return count_audit_outcomes(results)


def finite_reward(value: object) -> float | None:
    """Return a numeric reward as a finite float, or None when it is not one.

    Bools are not reward magnitudes. Python's ``json`` parses an integer literal
    such as ``10**1000`` exactly, and ``float()`` rejects it with
    ``OverflowError``; it is treated like the infinity it would overflow to.
    """
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


#: What summary.json's ``mean_reward`` is, written beside it so a reader of
#: the file alone (a 0.7 CI gate on ``jq .mean_reward``) can tell.
MEAN_REWARD_RULE = (
    "every trial, an unscored one as 0, over mean_reward_n trials; "
    "mean_reward_scored_only is over scored trials only (BenchFlow 0.7's mean_reward)"
)


def mean_scored_reward(results: Iterable[Mapping[str, Any]]) -> float | None:
    """Mean reward over scored rollouts only, or None when nothing scored.

    BenchFlow 0.7's mean reward, kept as ``mean_reward_scored_only``; the
    default ``mean_reward`` is :func:`mean_reward_every_trial`. A rollout is
    scored when ``rewards.reward`` is a finite numeric value. Bools are
    excluded — ``classify_result`` treats a persisted ``true`` as a pass
    (``True == 1``), but a bool is not a reward magnitude — and so are
    non-finite or float-overflowing values, which the resume path can feed in
    unvalidated (Python's ``json`` round-trips NaN and huge integers).

    A trial the plugin guard refused (:func:`is_guard_refusal`) has no reward
    either, but counts here as 0: it is the agent's disqualification, and
    leaving it out would let a refusal planted only where the agent failed
    raise the mean. So does one whose final verify left no
    usable reward (:func:`is_unusable_reward`).
    """
    scored = _scored_rewards(results)
    return sum(scored) / len(scored) if scored else None


def scored_trial_count(results: Iterable[Mapping[str, Any]]) -> int:
    """The number of trials in :func:`mean_scored_reward`, including counted refusals."""
    return len(_scored_rewards(results))


def mean_reward_every_trial(results: Iterable[Mapping[str, Any]]) -> float | None:
    """Mean reward over every rollout, an unscored one counting as 0.

    None only when there is no rollout. Leaving errored rollouts out of the
    mean let an agent that errors outscore one that fails cleanly; the Rust
    ``bench`` 0.8.2 counts every trial the same way for its pass rate and
    pass@k. Which rewards count as scored is :func:`mean_scored_reward`'s rule.
    """
    rows = list(results)
    return sum(_scored_rewards(rows)) / len(rows) if rows else None


def mean_reward_caveat(results: Iterable[Mapping[str, Any]]) -> str | None:
    """:func:`below_zero_caveat` over result rows (scored by
    :func:`mean_scored_reward`'s rule)."""
    rows = list(results)
    rewards = _scored_rewards(rows)
    return below_zero_caveat(rewards, unscored=len(rows) - len(rewards))


def below_zero_caveat(rewards: Iterable[float], *, unscored: int) -> str | None:
    """Why the every-trial mean reward can favour errors here, or None.

    A task may widen its ``reward_range`` below 0 (``[-1.0, 1.0]`` scores
    deliberate harm below doing nothing). The every-trial mean counts an
    unscored trial as 0, which is above such a reward, so there an agent
    that errors can score above one scored below 0. Only the mean is
    affected: an unscored trial never passes, so the solve rate and pass@k
    still never favour errors. None when no trial is unscored or no scored
    reward is below 0.
    """
    below = [r for r in rewards if r < 0]
    if not unscored or not below:
        return None
    return (
        f"{len(below)} scored reward(s) are below 0 (lowest {min(below):g}); "
        f"the mean reward counts each of the {unscored} unscored trial(s) as 0, "
        "above them, so read the scored-only mean reward too."
    )


def _scored_rewards(results: Iterable[Mapping[str, Any]]) -> list[float]:
    rewards = []
    for row in results:
        reward = finite_reward(extract_reward(row))
        if reward is not None:
            rewards.append(reward)
        elif (
            reward_less_verdict(row.get("verifier_error")) == "refused"
            and classify_score_outcome(row) == "verifier_errored"
        ):
            rewards.append(0.0)
    return rewards


def pass_rate(*, passed: int, total: int) -> float:
    """Pass rate over all tasks."""
    return passed / total if total > 0 else 0.0


def pass_rate_excl_errors(*, passed: int, failed: int, refused: int = 0) -> float:
    """Pass rate excluding errored tasks.

    *refused* trials, the plugin guard's refusals and the trials whose final
    verify left no usable reward, stay in the denominator as failures: an
    error the agent can cause must not raise the rate.
    """
    completed = passed + failed + refused
    return passed / completed if completed > 0 else 0.0


def score_summary_fields(results: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Scoring fields shared by initial evaluation and scoring-only resume.

    Callers retain run configuration, solver usage, timing, and provenance; only
    fields derived from the current terminal scoring evidence are rebuilt.

    ``score`` and ``score_excl_errors`` are the scoring rule's
    (:mod:`benchflow.scoring`, named in ``scoring_rule``); ``scoring`` holds
    the rule's whole account: its counts by outcome and by who ended the
    trials with no score, its interval over tasks, the error, timeout and
    rate-limit rates and their warnings. Missing grades attributed to the task count in
    both ``failed`` and the diagnostic ``verifier_errored``.
    With no trial, or none left once errors are left out, a ratio stays 0.0
    as before.
    """
    from benchflow.scoring import rule_record, score, trial_record

    rows = list(results)
    rule = score(
        {
            **record,
            # The task is the interval's cluster; a row that names none is
            # its own.
            "task": record["task"] or record["trial"] or f"#{i}",
        }
        for i, record in enumerate(trial_record(row) for row in rows)
    )
    counts = count_score_outcomes(rows)
    unusable = count_unusable_rewards(rows)
    task_unusable = sum(task_verifier_failure(row) for row in rows)
    error_categories: Counter[str] = Counter()
    verifier_categories: Counter[str] = Counter()
    refusal_counts: Counter[str] = Counter()
    refusals = []
    integration_causes: Counter[str] = Counter()
    for row in rows:
        category = row.get("error_category") or classify_error(row.get("error"))
        if category:
            error_categories[category] += 1
        if category == AGENT_INTEGRATION:
            info = row.get("integration_failure_info")
            cause = info.get("cause") if isinstance(info, Mapping) else None
            integration_causes[cause if isinstance(cause, str) else "unknown"] += 1
        verifier_category = row.get(
            "verifier_error_category"
        ) or classify_verifier_error(row.get("verifier_error"))
        if verifier_category:
            verifier_categories[verifier_category] += 1
        reason = row.get("verifier_error")
        status = verifier_status(row.get("rewards"), reason)
        if status:
            refusal_counts[status] += 1
            refusals.append(
                {
                    "task_name": row.get("task_name"),
                    "rollout_name": row.get("rollout_name"),
                    "status": status,
                    "reason": reason,
                }
            )
    refused = count_guard_refusals(rows)
    ratio = rule.score if rule.score is not None else 0.0
    scored_ratio = rule.score_excl_errors if rule.score_excl_errors is not None else 0.0
    return {
        "schema_version": 2,
        "total": len(rows),
        "passed": counts["passed"],
        "failed": counts["failed"],
        "errored": counts["errored"],
        # Diagnostic count: a task-side missing grade also belongs in failed.
        "verifier_errored": counts["verifier_errored"] + task_unusable,
        "task_unusable_rewards": task_unusable,
        "unscored": rule.n - rule.n_excl_errors,
        # Unscored trials the plugin guard refused: failures in the
        # error-excluding score and the mean reward.
        "guard_refusals": refused,
        # Trials whose test.sh the verifier's network refused something:
        # scored as test.sh says and flagged (result.json's
        # verifier_network_refused), or, written before 0.10.1, ended
        # "verifier network refused" (unscored, 0 in mean_reward). Any of them
        # flags the job (the run card says so).
        "verifier_network_refusals": sum(
            1
            for row in rows
            if row.get("verifier_network_refused")
            or is_verifier_network_refusal(row.get("verifier_error"))
        ),
        # Trials with a held compose service that Docker restarted, or that
        # exited after start-up and did not start again: scored as test.sh
        # says, each flagged for a read; the run card counts them. A one-shot
        # service done at start-up is the task's own shape, not counted.
        "held_restarts": sum(1 for row in rows if row.get("held_after_restart")),
        "held_exits": sum(
            1
            for row in rows
            if any(
                isinstance(e, dict) and e.get("phase") != "start-up"
                for e in row.get("held_exited") or []
            )
        ),
        # Trials that ended "network policy breached": BenchFlow's
        # network rules no longer held; unscored, 0 in mean_reward, and any of
        # them flags the job (the run card says so).
        "network_policy_breaches": sum(
            1 for row in rows if is_network_policy_breach(row.get("verifier_error"))
        ),
        # Verifier-errored trials whose final verify left no usable reward:
        # failures in the same two figures.
        "unusable_rewards": unusable,
        # Failed trials the verifier scored 0 by its own evidence (a guard
        # problem, a refusal marker): counted in "failed", told apart here.
        "verifier_scored_zero": sum(
            1
            for row in rows
            if classify_score_outcome(row) == "failed" and verifier_scored_zero(row)
        ),
        # Of those, the trials whose tests ran past the verifier's time limit.
        "grading_timeouts": sum(
            1
            for row in rows
            if classify_score_outcome(row) == "failed" and grading_timed_out(row)
        ),
        "pass": counts["passed"],
        "fail": counts["failed"],
        "error": counts["errored"],
        "idle_timeout": error_categories.get(IDLE_TIMEOUT, 0),
        "error_categories": dict(error_categories) or None,
        "verifier_error_categories": dict(verifier_categories) or None,
        "verifier_status_counts": dict(refusal_counts),
        "verifier_refusals": refusals,
        # Trials whose agent integration broke (unscored, never 0), by cause.
        "integration_failures": {
            "total": sum(integration_causes.values()),
            "by_cause": dict(sorted(integration_causes.items())),
        },
        "score": f"{ratio:.1%}",
        "score_ratio": ratio,
        "score_excl_errors": f"{scored_ratio:.1%}",
        "score_excl_errors_ratio": scored_ratio,
        # Beside the score: the trials whose model refused or a content
        # filter stopped (not the plugin guard's refusals above), and those a
        # trial budget stopped, each in the score as graded, with their rates
        # over every trial (benchflow.scoring).
        "model_refusals": rule.model_refusals,
        "model_refusal_rate": rule.rates()["model_refusal"],
        "budget_stops": rule.budget_stops,
        "budget_stop_rate": rule.rates()["budget_stop"],
        # The rule both figures follow, and its whole account of the trials
        # (benchflow.scoring).
        "scoring_rule": rule_record(),
        "scoring": rule.to_dict(),
        # Every trial counted (an unscored one as 0), and the mean over scored
        # trials only (BenchFlow 0.7's mean_reward), each with its n and the
        # rule named in the file itself (DF-p4-upgrader-1).
        "mean_reward": mean_reward_every_trial(rows),
        "mean_reward_rule": MEAN_REWARD_RULE,
        "mean_reward_n": len(rows),
        "mean_reward_scored_only": mean_scored_reward(rows),
        "mean_reward_scored_only_n": scored_trial_count(rows),
        # Set when a scored reward is below 0 and some trial is unscored: the
        # every-trial mean then counts an error above those rewards.
        "mean_reward_caveat": mean_reward_caveat(rows),
    }


def unscored_note(unscored: int, scored_only: float | None) -> str:
    """What a headline score does with the trials BenchFlow did not score,
    for the same line as the number: ``counts 2 unscored trials as 0;
    scored only: 50.0%``. The score (``benchflow.score.v1``) counts every
    trial, an unscored one as 0, and is not to be read or copied without
    this; "" when every trial was scored, so the line stays the plain
    number. *scored_only* is the score over the scored trials
    (``score_excl_errors``), None when there is none."""
    if unscored <= 0:
        return ""
    trials = "trial" if unscored == 1 else "trials"
    only = f"{scored_only:.1%}" if scored_only is not None else "none scored"
    return f"counts {unscored} unscored {trials} as 0; scored only: {only}"


def result_unscored_count(result: Any) -> int:
    """How many trials the scored-only denominator excludes."""

    def count(name: str) -> int:
        value = getattr(result, name, 0)
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    total = count("total")
    rule = getattr(result, "scoring", None)
    if isinstance(rule, Mapping) and isinstance(rule.get("n_excl_errors"), int):
        unscored = total - rule["n_excl_errors"]
    else:
        unscored = (
            count("errored")
            + count("verifier_errored")
            - count("guard_refused")
            - count("task_unusable_rewards")
        )
    return max(0, min(unscored, total))


def result_unscored_note(result: Any) -> str:
    unscored = result_unscored_count(result)
    counted = result.total - unscored if unscored else 0
    return unscored_note(unscored, result.passed / counted if counted else None)


def summary_unscored_note(summary: Mapping[str, Any]) -> str:
    """:func:`unscored_note` for a summary.json: the trials left out of
    ``score_excl_errors``' n (the scoring rule's own counts when the
    summary carries them, else its scored trials and the refusals it counts
    as failed), and that figure."""

    def count(data: Mapping[str, Any], name: str) -> int:
        value = data.get(name)
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    rule = summary.get("scoring")
    if isinstance(rule, Mapping) and "n" in rule and "n_excl_errors" in rule:
        total, counted = count(rule, "n"), count(rule, "n_excl_errors")
    else:
        # Without the failed count it can't tell a failed trial from an
        # unscored one: say nothing rather than call failures unscored.
        if not all(
            isinstance(summary.get(name), int)
            and not isinstance(summary.get(name), bool)
            for name in ("total", "passed", "failed")
        ):
            return ""
        total = count(summary, "total")
        counted = sum(
            count(summary, name) for name in ("passed", "failed", "guard_refusals")
        )
        if "task_unusable_rewards" not in summary:
            # Older summaries kept unusable rewards out of failed.
            counted += count(summary, "unusable_rewards")
    return unscored_note(
        total - counted, count(summary, "passed") / counted if counted else None
    )
