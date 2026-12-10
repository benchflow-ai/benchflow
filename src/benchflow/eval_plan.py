"""Planning logic for ``bench eval run`` — the pure core of the CLI command.

``bench eval run`` (defined in :mod:`benchflow.cli.main`, pinned there by the
oracle-chokepoint tests) is a thin parse → request → plan → run → report shell.
This module owns the **plan** step: it takes an :class:`EvalCreateRequest` of raw
CLI flags and turns them into an :class:`EvalPlan` — the disambiguated source,
the normalized agent/model/timeout/effort values, the resolved Environment-plane
manifest, and a factory for the :class:`~benchflow.evaluation.EvaluationConfig`
shared by the ``--source-repo`` and ``--tasks-dir`` batch paths.

The planning logic has no console or process-exit side effects. Validation
failures raise :class:`EvalPlanError` carrying the exact message the CLI used to
print; the CLI catches it, renders it in red, and exits non-zero. This keeps the
"choose one source", "worker-concurrency needs a batch source", manifest-load,
usage-tracking, idle-timeout, and reasoning-effort rules in one testable place
while leaving the actual run/report (asyncio, hosted-env dispatch, result
printing) to the CLI shell.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from benchflow._utils.config import (
    DEFAULT_AGENT_IDLE_TIMEOUT_SEC,
    normalize_agent_idle_timeout,
    normalize_reasoning_effort,
    normalize_sandbox_user,
)
from benchflow.agents.registry import parse_agent_spec
from benchflow.budget import Budget
from benchflow.errors import UserError
from benchflow.evaluation import DEFAULT_AGENT, EvaluationConfig, effective_model
from benchflow.integrity.constants import normalize_integrity_mode
from benchflow.loop_strategies import (
    SINGLE_SHOT,
    LoopStrategySpec,
    parse_loop_strategy_spec,
)
from benchflow.review.options import ReviewerConfig
from benchflow.sandbox.providers import (
    extra_install_hint,
    is_known_provider,
    provider_extra,
    providers_phrase,
    sandbox_sdk_missing,
)
from benchflow.skill_policy import (
    SKILL_MODE_NO_SKILL,
    SKILL_MODE_SELF_GEN,
    SKILL_MODE_WITH_SKILL,
)
from benchflow.trial_budget import TrialBudget
from benchflow.usage_tracking import UsageTrackingConfig

if TYPE_CHECKING:
    from benchflow.environment.manifest import EnvironmentManifest

__all__ = [
    "EvalCreateRequest",
    "EvalPlan",
    "EvalPlanError",
    "build_eval_plan",
]


class EvalPlanError(ValueError, UserError):
    """A ``bench eval run`` validation failure.

    Carries the operator-facing ``message`` exactly as the CLI used to print it
    (without Rich markup). ``hint``, when given, is its next step. The CLI
    exits with ``exit_code``: 2, a usage mistake (a flag value, an unknown
    name, a missing path), unless the machine is the problem (1, a missing
    optional dependency).
    """

    def __init__(
        self, message: str, *, hint: str | None = None, exit_code: int = 2
    ) -> None:
        super().__init__(message)
        if hint is not None:
            self.hint = hint
        self.exit_code = exit_code


@dataclass
class EvalCreateRequest:
    """Raw ``bench eval run`` flags relevant to planning.

    Mirrors the subset of ``eval_run`` parameters consumed by
    :func:`build_eval_plan`. Execution-only flags (the ``source_env_*`` hosted-run
    knobs, ``source_path``/``source_ref``, and the worker run details) are passed
    straight through by the CLI and are not modeled here.
    """

    config_file: Path | None = None
    tasks_dir: Path | None = None
    source_repo: str | None = None
    source_env: str | None = None
    agent: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    harness: str | None = None
    environment: str | None = None
    usage_tracking: str | None = None
    environment_manifest: Path | None = None
    state: str | None = None
    config_override: str | None = None
    checkpoints: str | None = None
    # None: not given (a run config's own, else 3).
    checkpoint_keep: int | None = None
    freeze_workspace: bool = False
    # --keep-sandbox: never, on-failure or always (None keeps the config's).
    keep_sandbox: str | None = None
    # --accept-deviations: why the run differs from its run-reference.toml.
    accept_deviations: str | None = None
    fresh_install: bool = False
    skip_agent_install: bool = False
    allow_cloud_metadata: bool = False
    allow_cloud_credential_file: bool = False
    allow_task_processes_with_credentials: bool = False
    scoped_credentials: tuple[str, ...] = ()
    integrity: str | None = None
    # --verifier-sandbox: task or separate (None keeps the config's, else task).
    verifier_sandbox: str | None = None
    retry_from_checkpoint: str | None = None
    retry_prompt: str | None = None
    retry_resume_session: bool = False
    max_cost_usd: float | None = None
    max_sandbox_seconds: float | None = None
    max_tokens: int | None = None
    max_rollouts: int | None = None
    # --token-budget / --turn-budget: each trial's own budget, enforced by
    # the model proxy (benchflow.trial_budget).
    token_budget: int | None = None
    turn_budget: int | None = None
    prompt: list[str] | None = None
    concurrency: int | None = None
    build_concurrency: int | None = None
    warm_pool: int | None = None
    worker_concurrency: int | None = None
    worker_retries: int = 1
    worker_start_stagger_sec: float = 1.0
    agent_idle_timeout: str | None = None
    jobs_dir: str | None = None
    # A new timestamped job instead of resuming the latest one in jobs_dir,
    # or an explicit job folder name (new or to resume).
    fresh: bool = False
    job_name: str | None = None
    # A named job that ran with other settings is refused; with this, its
    # earlier trials are set aside and run again (Evaluation(restart_changed=)).
    restart_changed: bool = False
    # CI gates and a machine-readable result.
    fail_under: float | None = None
    fail_on: list[str] | None = None
    summary_out: Path | None = None
    codex_apps_policy: str | None = field(default=None, kw_only=True)
    sandbox_user: str | None = "agent"
    # The shared callback records presence for CLI and direct Python calls:
    # an explicit default or root sentinel overrides YAML just like any value.
    sandbox_user_explicit: bool = field(default=False, kw_only=True)
    sandbox_setup_timeout: int | None = None
    verifier_setup_timeout: int | None = None
    context_root: Path | None = None
    base_image_override: str | None = None
    separate_verifier: bool = False
    separate_verifier_include: tuple[str, ...] = ()
    skills_dir: Path | None = None
    skill_mode: str = SKILL_MODE_NO_SKILL
    skill_creator_dir: Path | None = None
    self_gen_no_internet: bool = False
    loop_strategy: str | None = None
    agent_env: dict[str, str] = field(default_factory=dict)
    reviewer: ReviewerConfig | None = None
    include: list[str] | None = None
    exclude: list[str] | None = None
    dataset: str | None = None
    registry: str | None = None
    ignore_bench_version: bool = False
    task_manifest_out: Path | None = None
    run_config_out: Path | None = None
    health_summary_out: Path | None = None
    expected_tasks: int | None = None
    canonicalize: str = "none"
    canonical_selection_out: Path | None = None
    canonical_jobs_dir: Path | None = None
    retry_policy: str = "default"
    retry_attempts: int | None = None
    retry_concurrency: int | None = None
    publish_hf: str | None = None
    hf_prefix: str | None = None
    hf_public_read_check: bool = False
    publish_bucket: str | None = None
    public: bool = False
    eval_results_model: str | None = None
    eval_results_dataset: str | None = None
    eval_results_task: str | None = None
    matrix: Path | None = None
    trials: int = 1
    # Set by run_matrix_eval on each trial job's request: the job reports
    # itself but applies no gate and never exits; the matrix gates once at
    # its end (DX-F-MATRIX-STOP). Not a flag.
    matrix_trial: bool = False
    seeds: str | None = None
    n_tasks: int | None = None
    sample_seed: int | None = None
    timeout_multiplier: float | None = None
    extra_instruction: str | None = None


@dataclass
class EvalPlan:
    """Normalized, validated inputs for the ``bench eval run`` run step.

    Holds every value the CLI shell needs after planning: the normalized
    agent/timeout/effort, the resolved manifest, the parsed include/exclude sets,
    and a :meth:`make_eval_config` factory for the ``EvaluationConfig`` shared by
    the ``--source-repo`` and ``--tasks-dir`` batch paths. Flags like
    ``usage_tracking_overridden`` and ``output_jobs_dir`` are precomputed so the
    shell stays declarative.
    """

    request: EvalCreateRequest
    eval_agent: str
    eval_reasoning_effort: str | None
    eval_environment: str
    eval_concurrency: int
    eval_prompts: list[str | None] | None
    eval_agent_idle_timeout: int | None
    eval_usage_tracking: UsageTrackingConfig
    usage_tracking_overridden: bool
    sandbox_user: str | None
    output_jobs_dir: str
    # The job folder to run into: None resumes the latest (the default).
    job_name: str | None
    eval_env_manifest: EnvironmentManifest | None
    eval_config_override: dict | None
    eval_loop_strategy: LoopStrategySpec | None
    parsed_env: dict[str, str]
    include_tasks: set[str]
    exclude_tasks: set[str]
    eval_seeds: list[int] | None = None
    # "acp" (default) or "native"; checked against the agent at planning.
    eval_harness: str = "acp"

    @property
    def eval_budget(self) -> Budget | None:
        """The per-job cap from --max-cost-usd/-sandbox-seconds/-tokens/-rollouts."""
        req = self.request
        caps = (
            req.max_cost_usd,
            req.max_sandbox_seconds,
            req.max_tokens,
            req.max_rollouts,
        )
        if all(c is None for c in caps):
            return None
        return Budget(
            max_cost_usd=req.max_cost_usd,
            max_sandbox_seconds=req.max_sandbox_seconds,
            max_tokens=req.max_tokens,
            max_rollouts=req.max_rollouts,
        )

    @property
    def eval_trial_budget(self) -> TrialBudget | None:
        """Each trial's budget from --token-budget and --turn-budget."""
        return TrialBudget.coerce(
            {"tokens": self.request.token_budget, "turns": self.request.turn_budget}
        )

    def make_eval_config(
        self,
        source_provenance: dict[str, Any] | None = None,
        dataset_name: str | None = None,
        dataset_version: str | None = None,
        dataset_task_digests: dict[str, str] | None = None,
        include_tasks: set[str] | None = None,
        exclude_tasks: set[str] | None = None,
    ) -> EvaluationConfig:
        """Build the ``EvaluationConfig`` shared by the source-repo / tasks-dir paths.

        ``effective_model`` is resolved here (lazily, per call) rather than during
        planning so that, exactly as before, the no-source path can fall through
        to its "provide a source" error without an agent-without-default-model
        first raising ``ValueError``.

        ``dataset_*`` are set only by the ``--dataset`` registry path, so every
        result.json/config.json from a pinned run carries its dataset identity
        and per-task content digest.
        """
        req = self.request
        return EvaluationConfig(
            **self.eval_config_settings(
                source_provenance=source_provenance,
                dataset_name=dataset_name,
                dataset_version=dataset_version,
                dataset_task_digests=dataset_task_digests,
                include_tasks=include_tasks,
                exclude_tasks=exclude_tasks,
            ),
            model=effective_model(self.eval_agent, req.model, self.parsed_env),
            # The model above is resolved: only the request says whether
            # --model named it (the run card's "given").
            model_given=bool(req.model),
        )

    def eval_config_settings(
        self,
        source_provenance: dict[str, Any] | None = None,
        dataset_name: str | None = None,
        dataset_version: str | None = None,
        dataset_task_digests: dict[str, str] | None = None,
        include_tasks: set[str] | None = None,
        exclude_tasks: set[str] | None = None,
    ) -> dict[str, Any]:
        """:meth:`make_eval_config`'s EvaluationConfig arguments but the model,
        as the flags give them, before EvaluationConfig checks them together
        (a ``--config`` run checks them with its file's: cli.main._flag_settings).
        """
        req = self.request
        return dict(
            agent=self.eval_agent,
            reasoning_effort=self.eval_reasoning_effort,
            harness=self.eval_harness,
            environment=self.eval_environment,
            concurrency=self.eval_concurrency,
            build_concurrency=req.build_concurrency,
            warm_pool=req.warm_pool,
            prompts=self.eval_prompts,
            agent_idle_timeout=self.eval_agent_idle_timeout,
            agent_idle_timeout_given=req.agent_idle_timeout is not None,
            checkpoints=req.checkpoints,
            checkpoint_keep=3 if req.checkpoint_keep is None else req.checkpoint_keep,
            freeze_workspace=req.freeze_workspace,
            keep_sandbox=req.keep_sandbox or "never",
            accept_deviations=req.accept_deviations,
            fresh_install=req.fresh_install,
            skip_agent_install=req.skip_agent_install,
            allow_cloud_metadata=req.allow_cloud_metadata,
            allow_cloud_credential_file=req.allow_cloud_credential_file,
            allow_task_processes_with_credentials=req.allow_task_processes_with_credentials,
            scoped_credentials=req.scoped_credentials,
            integrity=normalize_integrity_mode(req.integrity),
            verifier_sandbox=req.verifier_sandbox or "task",
            retry_from_checkpoint=req.retry_from_checkpoint,
            retry_prompt=req.retry_prompt,
            retry_resume_session=req.retry_resume_session,
            budget=self.eval_budget,
            trial_budget=self.eval_trial_budget,
            agent_env=self.parsed_env,
            reviewer=ReviewerConfig.coerce(req.reviewer),
            codex_apps_policy=req.codex_apps_policy,
            sandbox_user=self.sandbox_user,
            sandbox_setup_timeout=(
                120 if req.sandbox_setup_timeout is None else req.sandbox_setup_timeout
            ),
            sandbox_setup_timeout_given=req.sandbox_setup_timeout is not None,
            verifier_setup_timeout=req.verifier_setup_timeout,
            context_root=str(req.context_root) if req.context_root else None,
            base_image_override=req.base_image_override,
            separate_verifier=req.separate_verifier,
            separate_verifier_include=req.separate_verifier_include,
            skills_dir=str(req.skills_dir) if req.skills_dir else None,
            skill_mode=req.skill_mode,
            skill_creator_dir=(
                str(req.skill_creator_dir) if req.skill_creator_dir else None
            ),
            self_gen_no_internet=req.self_gen_no_internet,
            source_provenance=source_provenance,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            dataset_task_digests=dataset_task_digests or {},
            include_tasks=(
                include_tasks if include_tasks is not None else self.include_tasks
            ),
            exclude_tasks=(
                exclude_tasks if exclude_tasks is not None else self.exclude_tasks
            ),
            usage_tracking=self.eval_usage_tracking,
            environment_manifest=self.eval_env_manifest,
            config_override=self.eval_config_override,
            loop_strategy=self.eval_loop_strategy,
            seeds=self.eval_seeds,
            n_tasks=req.n_tasks,
            sample_seed=req.sample_seed,
            timeout_multiplier=req.timeout_multiplier,
            extra_instruction=req.extra_instruction,
            # no --agent means DEFAULT_AGENT; the CLI warns once.
            agent_defaulted=req.agent is None,
        )


def _normalize_eval_agent(agent_spec: str) -> str:
    """Normalize an eval agent spec, rejecting non-ACP protocols.

    Mirrors the old ``_normalize_eval_agent_or_exit`` rule but raises
    :class:`EvalPlanError` instead of exiting, so the CLI shell owns the exit.
    """
    from benchflow.agents.registry import is_operator_script
    from benchflow.agents.scripts import normalize_script

    if is_operator_script(agent_spec):
        try:
            return normalize_script(agent_spec)
        except (OSError, ValueError) as exc:
            raise EvalPlanError(str(exc)) from None
    protocol, canonical_agent = parse_agent_spec(agent_spec)
    if protocol not in ("acp", "acpx"):
        raise EvalPlanError(f"Unsupported eval agent protocol: {protocol}")
    if protocol == "acpx":
        return f"acpx/{canonical_agent}"
    _refuse_unknown_bare_agent(canonical_agent)
    return canonical_agent


def _refuse_unknown_bare_agent(name: str) -> None:
    """An unregistered one-word agent name is a usage error.

    It used to fall through to the raw-command path: the run created a job,
    defaulted the model and failed minutes later (or ran a misspelt name as a
    command). A command with arguments (``myagent --acp``) is still accepted
    as a raw ACP command, and namespaced specs (``acp:pi``) resolve as before.
    """
    from benchflow.agents.registry import is_scripted_agent, resolve_agent
    from benchflow.runtime import check_agent_names

    if is_scripted_agent(name) or any(c.isspace() for c in name):
        return
    try:
        # A close misspelling gets the SDK's "did you mean" message.
        check_agent_names([name])
    except ValueError as exc:
        raise EvalPlanError(
            f"{exc} No job was created.", hint=_AGENT_NAME_NEXT
        ) from None
    try:
        resolve_agent(name)
    except KeyError as exc:
        message = str(exc.args[0]) if exc.args else f"Unknown agent: {name!r}"
        raise EvalPlanError(
            f"{message} (`bench agents` shows the registered agents; to run a "
            "command as the agent, give it with its arguments, e.g. 'myagent --acp')",
            hint=_AGENT_NAME_NEXT,
        ) from None


_AGENT_NAME_NEXT = "pass -a with a name `bench agents` lists"
_EXTRA_NEXT = "run that install command, then `bench doctor` checks this machine"

FAIL_ON_CHOICES = ("timeout", "error", "verifier-error", "effort-mismatch")


def split_fail_on(values: list[str] | None) -> list[str]:
    """``--fail-on timeout,error`` and repeated ``--fail-on`` flags, flattened."""
    return [v.strip() for raw in values or [] for v in raw.split(",") if v.strip()]


def _fresh_job_name(jobs_dir: Path) -> str:
    """A timestamped job name not yet used under ``jobs_dir``."""
    from datetime import datetime

    base = datetime.now().strftime("%Y-%m-%d__%H-%M-%S")
    name, n = base, 1
    while (jobs_dir / name).exists():
        n += 1
        name = f"{base}-{n}"
    return name


def build_eval_plan(request: EvalCreateRequest) -> EvalPlan:
    """Validate and normalize ``bench eval run`` flags into an :class:`EvalPlan`.

    Raises :class:`EvalPlanError` for any validation failure, carrying the exact
    operator-facing message (no Rich markup). Performs no console or process-exit
    side effects.
    """
    parsed_env = request.agent_env
    include_tasks = set(request.include) if request.include else set()
    exclude_tasks = set(request.exclude) if request.exclude else set()

    sources = [
        bool(request.config_file),
        bool(request.tasks_dir),
        bool(request.source_repo),
        bool(request.source_env),
        bool(request.dataset),
    ]
    if sum(sources) > 1:
        raise EvalPlanError(
            "Choose only one source: --config, --tasks-dir, --source-repo, "
            "--source-env, or --dataset"
        )
    if request.registry and not request.dataset:
        raise EvalPlanError("--registry requires --dataset")
    if request.ignore_bench_version and not request.dataset:
        raise EvalPlanError("--ignore-bench-version requires --dataset")
    if request.matrix is not None and not (
        request.tasks_dir or request.dataset or request.source_repo
    ):
        raise EvalPlanError(
            "--matrix needs a task folder, a task named by repository or --dataset"
        )
    if request.trials < 1:
        raise EvalPlanError("--trials must be >= 1")
    if request.n_tasks is not None and request.n_tasks < 1:
        raise EvalPlanError("--n-tasks must be at least 1")
    if request.timeout_multiplier is not None and request.timeout_multiplier <= 0:
        raise EvalPlanError("--timeout-multiplier must be positive")
    if request.verifier_sandbox is not None:
        from benchflow.task.verifier_sandbox import normalize_verifier_sandbox

        try:
            normalize_verifier_sandbox(request.verifier_sandbox)
        except ValueError as exc:
            raise EvalPlanError(f"--verifier-sandbox: {exc}") from None
    if request.keep_sandbox is not None:
        from benchflow.rollout._keep_sandbox import normalize_policy

        try:
            normalize_policy(request.keep_sandbox)
        except ValueError as exc:
            raise EvalPlanError(f"--keep-sandbox: {exc}") from None
    eval_seeds: list[int] | None = None
    if request.seeds is not None:
        from benchflow.embodied.rollouts import parse_seeds

        try:
            eval_seeds = parse_seeds(request.seeds)
        except ValueError as exc:
            raise EvalPlanError(f"Invalid --seeds {request.seeds!r}: {exc}") from None
        if not (request.tasks_dir or request.source_repo):
            raise EvalPlanError("--seeds requires --tasks-dir or --source-repo")
        if request.matrix is not None or request.trials > 1:
            raise EvalPlanError("--seeds cannot be combined with --matrix or --trials")
        if request.worker_concurrency is not None:
            raise EvalPlanError("--seeds cannot be combined with --worker-concurrency")
    if request.trials > 1 and not (
        request.tasks_dir or request.dataset or request.source_repo
    ):
        # Only the matrix expansion consumes trials (--trials alone is a
        # one-entry matrix of the run's own agent and model); a config file
        # or hosted env would silently do one trial per task while the
        # caller believes it ran N. Per-trial requests created by
        # run_matrix_eval bypass this planner by design.
        raise EvalPlanError(
            "--trials > 1 needs a task folder, a task named by repository or "
            "--dataset; a --config file repeats tasks with a job config's "
            "n_attempts, and a --source-env run with "
            "--source-env-rollouts-per-example"
        )
    if request.expected_tasks is not None and request.expected_tasks < 1:
        raise EvalPlanError("--expected-tasks must be >= 1")
    if request.canonicalize not in {"none", "one-healthy-per-task"}:
        raise EvalPlanError("--canonicalize must be 'none' or 'one-healthy-per-task'")
    if request.canonical_selection_out and request.canonicalize == "none":
        raise EvalPlanError("--canonical-selection-out requires --canonicalize")
    if request.canonical_jobs_dir and not request.canonical_selection_out:
        raise EvalPlanError("--canonical-jobs-dir requires --canonical-selection-out")
    if request.retry_policy not in {"default", "unscored-only"}:
        raise EvalPlanError("--retry-policy must be 'default' or 'unscored-only'")
    if request.retry_attempts is not None and request.retry_attempts < 0:
        raise EvalPlanError("--retry-attempts must be >= 0")
    if request.retry_concurrency is not None and request.retry_concurrency < 1:
        raise EvalPlanError("--retry-concurrency must be >= 1")
    if request.source_env:
        # The publish step runs after a job's trials; a hosted run has none, so
        # these would upload nothing and say nothing: refuse them first.
        publish = [
            flag
            for flag, value in (
                ("--publish-hf", request.publish_hf),
                ("--publish-bucket", request.publish_bucket),
                ("--public", request.public),
                ("--hf-prefix", request.hf_prefix),
                ("--hf-public-read-check", request.hf_public_read_check),
            )
            if value not in (None, False)
        ]
        if publish:
            one = len(publish) == 1
            raise EvalPlanError(
                f"{', '.join(publish)} {'is' if one else 'are'} not supported with "
                "--source-env: a --source-env run is never published, so nothing "
                "would be uploaded",
                hint="run it without the publish flags. No bench command publishes "
                "a --source-env run; in Python, publish_folder_to_hf or "
                "publish_folder_to_bucket (benchflow.publish.huggingface) takes its "
                "folder, <jobs-dir>/hosted-env/<run>, and leaves its raw "
                "hosted_env/ output out",
            )
    if request.hf_prefix and not (request.publish_hf or request.publish_bucket):
        raise EvalPlanError("--hf-prefix requires --publish-hf or --publish-bucket")
    if request.public and not (request.publish_hf or request.publish_bucket):
        raise EvalPlanError("--public requires --publish-hf or --publish-bucket")
    if request.eval_results_model and not (
        request.eval_results_dataset and request.eval_results_task
    ):
        raise EvalPlanError(
            "--eval-results-model requires --eval-results-dataset and --eval-results-task"
        )
    from benchflow._utils.command_hints import looked_in

    if request.tasks_dir and not Path(request.tasks_dir).exists():
        raise EvalPlanError(
            f"--tasks-dir not found: {looked_in(request.tasks_dir)}",
            hint="pass a local task folder; a task on GitHub goes in "
            "--source-repo and --source-path, or `bench run org/repo/path`",
        )
    if request.matrix is not None and not Path(request.matrix).is_file():
        raise EvalPlanError(f"--matrix not found: {request.matrix}")
    if request.context_root and not Path(request.context_root).is_dir():
        raise EvalPlanError(f"--context-root not found: {request.context_root}")
    if request.base_image_override is not None:
        image = request.base_image_override.strip()
        if not image or any(char.isspace() for char in image):
            raise EvalPlanError(
                "--base-image-override must be a non-empty image reference"
            )
    # Validate --config here so a typo'd / missing / non-file path becomes a clean
    # CLI error instead of a raw FileNotFoundError/IsADirectoryError traceback from
    # the bare open() in Evaluation.from_yaml.
    if request.config_file and not Path(request.config_file).is_file():
        raise EvalPlanError(
            f"--config not found: {looked_in(request.config_file)}",
            hint="pass the path of a run config YAML file, relative to this "
            "folder or absolute",
        )
    # Validate the --source-repo shape up front (it's otherwise checked deep in
    # resolve_source_with_metadata, after planning, where the ValueError escapes
    # as a traceback). Match that resolver's semantics — split("/", 1) into two
    # non-empty parts — so this guard never rejects a shape the resolver accepts.
    if request.source_repo is not None:
        parts = str(request.source_repo).split("/", 1)
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise EvalPlanError(
                f"Invalid --source-repo {request.source_repo!r}; expected 'org/repo' "
                "(e.g. benchflow-ai/skillsbench)"
            )
    if request.worker_concurrency is not None and not (
        request.tasks_dir or request.source_repo
    ):
        raise EvalPlanError(
            "--worker-concurrency is supported for --tasks-dir and --source-repo batch runs"
        )
    if request.source_env and request.reviewer is not None:
        raise EvalPlanError(
            "--reviewer-* options require local tasks; --source-env owns its scoring"
        )
    for flag, value in (
        ("--max-cost-usd", request.max_cost_usd),
        ("--max-sandbox-seconds", request.max_sandbox_seconds),
        ("--max-tokens", request.max_tokens),
        ("--max-rollouts", request.max_rollouts),
        ("--token-budget", request.token_budget),
        ("--turn-budget", request.turn_budget),
    ):
        if value is not None and not value > 0:
            raise EvalPlanError(f"{flag} must be > 0")
    if request.source_env and (
        request.token_budget is not None or request.turn_budget is not None
    ):
        raise EvalPlanError(
            "--token-budget and --turn-budget are not supported with --source-env: "
            "vf-eval runs the rollouts, and BenchFlow's model proxy, which "
            "enforces a trial budget, does not see their calls"
        )
    has_budget = any(
        v is not None
        for v in (
            request.max_cost_usd,
            request.max_sandbox_seconds,
            request.max_tokens,
            request.max_rollouts,
        )
    )
    if has_budget and request.worker_concurrency is not None:
        raise EvalPlanError(
            "--max-cost-usd/--max-sandbox-seconds/--max-tokens/--max-rollouts cap "
            "one job and are not supported with --worker-concurrency (each worker "
            "would get the whole budget)"
        )
    if has_budget and request.source_env:
        raise EvalPlanError(
            "--max-cost-usd/--max-sandbox-seconds/--max-tokens/--max-rollouts are "
            "not supported with --source-env (vf-eval runs the rollouts)"
        )
    if request.worker_retries < 0:
        raise EvalPlanError("--worker-retries must be >= 0")
    if request.worker_start_stagger_sec < 0:
        raise EvalPlanError("--worker-start-stagger-sec must be >= 0")

    eval_agent = (
        _normalize_eval_agent(request.agent)
        if request.agent is not None
        else DEFAULT_AGENT
    )
    # Only None means "unset" → default docker; an empty/whitespace --sandbox is a
    # typo and must reach the Invalid-sandbox check below, not be swallowed.
    eval_environment = (
        request.environment if request.environment is not None else "docker"
    )
    # --sandbox is ignored by hosted source-env runs (the hosted Verifiers
    # environment owns its harness), so only validate / preflight it for the
    # paths that actually use the local sandbox.
    if not request.source_env:
        if not is_known_provider(eval_environment):
            # Unknown sandbox values otherwise surface as a raw traceback per-task
            # once the rollout starts — reject them at planning instead.
            raise EvalPlanError(
                f"Invalid --sandbox {eval_environment!r}: choose {providers_phrase()}"
            )
        if eval_environment == "modal":
            # Fail fast with the actionable extra hint instead of surfacing a raw
            # ModuleNotFoundError deep inside the rollout (the in-sandbox guard in
            # sandbox/setup.py remains as defense-in-depth for programmatic callers).
            try:
                import modal  # noqa: F401
            except ModuleNotFoundError as exc:
                raise EvalPlanError(
                    "Missing optional dependency for 'modal' sandbox. "
                    f"Install it with {extra_install_hint(provider_extra('modal') or 'sandbox-modal')}.",
                    hint=_EXTRA_NEXT,
                    exit_code=1,
                ) from exc
        elif sandbox_sdk_missing(eval_environment):
            # Same fail-fast for the other extra-backed sandboxes: before this,
            # a missing Daytona SDK created the job, failed every rollout with
            # a chained traceback and recorded 0/N.
            extra = provider_extra(eval_environment) or f"sandbox-{eval_environment}"
            raise EvalPlanError(
                f"Missing optional dependency for {eval_environment!r} sandbox. "
                f"Install it with {extra_install_hint(extra)}.",
                hint=_EXTRA_NEXT
                + (
                    "; a Daytona run also needs DAYTONA_API_KEY"
                    if eval_environment == "daytona"
                    else ""
                ),
                exit_code=1,
            )
    eval_prompts = cast("list[str | None] | None", request.prompt)
    sandbox_user = normalize_sandbox_user(request.sandbox_user)
    from benchflow.agents.registry import is_operator_script
    from benchflow.agents.scripts import (
        ScriptBackendError,
        refuse_script_backend,
        validate_script_user,
    )

    if is_operator_script(eval_agent):
        try:
            # Refused here, not once the sandbox is up: the runner check used to
            # fail only after a Daytona sandbox had started.
            refuse_script_backend(eval_agent, eval_environment)
        except ScriptBackendError as exc:
            raise EvalPlanError(str(exc), hint=exc.hint) from None
        try:
            validate_script_user(sandbox_user)
        except ValueError as exc:
            raise EvalPlanError(str(exc)) from None
        if request.harness is not None or request.agent_env:
            raise EvalPlanError(
                "script: does not use a model harness or agent options; "
                "drop --harness and --agent-env, or choose a model agent"
            )
    if request.codex_apps_policy not in (None, "disabled", "inherit"):
        raise EvalPlanError("--codex-apps-policy must be disabled or inherit")
    if request.source_env and request.codex_apps_policy is not None:
        raise EvalPlanError(
            "--codex-apps-policy is not supported for hosted source environments"
        )
    eval_concurrency = request.concurrency if request.concurrency is not None else 4
    if eval_concurrency < 1:
        # A non-positive concurrency builds asyncio.Semaphore(0), which can never
        # be acquired and deadlocks the run — reject it up front instead.
        raise EvalPlanError(f"--concurrency must be >= 1 (got {eval_concurrency})")
    if request.build_concurrency is not None and request.build_concurrency < 1:
        raise EvalPlanError(
            f"--build-concurrency must be >= 1 (got {request.build_concurrency})"
        )
    if request.warm_pool is not None and not 0 <= request.warm_pool <= (
        # A --config file can set the concurrency: the pool is checked
        # against it once the file loads (evaluation.check_warm_pool).
        request.warm_pool
        if request.config_file and request.concurrency is None
        else eval_concurrency
    ):
        raise EvalPlanError(
            f"--warm-pool must be from 0 to --concurrency ({eval_concurrency}) "
            f"(got {request.warm_pool})"
        )
    if request.skill_mode not in {
        SKILL_MODE_NO_SKILL,
        SKILL_MODE_WITH_SKILL,
        SKILL_MODE_SELF_GEN,
    }:
        raise EvalPlanError(
            f"Invalid --skill-mode {request.skill_mode!r}: "
            "choose no-skill, with-skill, or self-gen"
        )
    eval_loop_strategy = None
    if request.loop_strategy is not None:
        try:
            eval_loop_strategy = parse_loop_strategy_spec(request.loop_strategy)
        except ValueError as exc:
            raise EvalPlanError(
                f"Invalid --loop-strategy {request.loop_strategy!r}: {exc}"
            ) from None
        k = eval_loop_strategy.params.get("k")
        if k is not None and not 1 <= k <= 10:
            raise EvalPlanError(
                f"Invalid --loop-strategy {request.loop_strategy!r}: "
                f"k must be between 1 and 10 (got {k})"
            )
        if eval_loop_strategy.name != SINGLE_SHOT:
            if request.prompt and len(request.prompt) > 1:
                raise EvalPlanError(
                    "--loop-strategy drives the prompt loop and conflicts "
                    "with multiple --prompt values"
                )
            if request.skill_mode == SKILL_MODE_SELF_GEN:
                raise EvalPlanError(
                    "--loop-strategy is not supported with --skill-mode self-gen"
                )
    if request.tasks_dir or request.source_repo:
        # Validate the agent/model pairing up front so an agent with no default
        # model (e.g. codex) reports a clean error instead of an uncaught
        # ValueError once the rollout starts. Only the --tasks-dir / --source-repo
        # paths take the model from --model here; --config and --source-env resolve
        # it from the YAML / hosted source later, so pre-validating those would
        # falsely reject a legitimately model-bearing config. The no-source case
        # is left to the CLI's "provide a source" error.
        try:
            planned_model = effective_model(eval_agent, request.model, parsed_env)
        except ValueError as exc:
            raise EvalPlanError(str(exc)) from None
        if request.token_budget is not None or request.turn_budget is not None:
            from benchflow.trial_budget import unenforceable_reason

            why = unenforceable_reason(eval_agent, planned_model, parsed_env)
            if why is not None:
                raise EvalPlanError(
                    f"--token-budget and --turn-budget cannot be enforced on "
                    f"{eval_agent}: {why}, and BenchFlow's model proxy is what "
                    "counts a trial's tokens and turns. No job was created.",
                    hint="run it with an API key, so its calls go through the proxy, "
                    "or drop the budget",
                )

    usage_tracking_overridden = request.usage_tracking is not None
    try:
        eval_usage_tracking = UsageTrackingConfig(mode=request.usage_tracking)
    except (TypeError, ValueError) as exc:
        raise EvalPlanError(f"Invalid usage tracking config: {exc}") from None
    from benchflow.agents.registry import agent_routes_own_model

    if (
        request.config_file is None
        and not request.source_env
        and eval_usage_tracking.with_env_defaults().mode == "required"
        and agent_routes_own_model(eval_agent)
    ):
        # Before a job exists; every trial's setup would refuse it anyway.
        from benchflow.task.plan_validation import own_model_route_usage_refusal

        raise EvalPlanError(own_model_route_usage_refusal(eval_agent))
    try:
        eval_agent_idle_timeout = normalize_agent_idle_timeout(
            request.agent_idle_timeout
            if request.agent_idle_timeout is not None
            else DEFAULT_AGENT_IDLE_TIMEOUT_SEC
        )
    except ValueError as exc:
        raise EvalPlanError(
            f"Invalid --agent-idle-timeout {request.agent_idle_timeout!r}: {exc}"
        ) from None
    try:
        eval_reasoning_effort = normalize_reasoning_effort(request.reasoning_effort)
    except ValueError as exc:
        raise EvalPlanError(
            f"Invalid --reasoning-effort {request.reasoning_effort!r}: {exc}"
        ) from None
    if request.config_file is None:
        # Before any sandbox: every way of asking counts, two that
        # differ are refused, and so is a level the model cannot take.
        from benchflow.effort_request import EffortRequestError, settle_effort

        try:
            # Refusals name the agent as the run named it.
            eval_reasoning_effort = settle_effort(
                eval_agent,
                request.model,
                eval_reasoning_effort,
                parsed_env,
                named_as=request.agent,
            ).effort
        except EffortRequestError as exc:
            raise EvalPlanError(
                f"Refused before launch: {exc}",
                hint=exc.hint or "ask for a level the model takes, in one way",
            ) from None
    from benchflow.native_harness.harnesses import check_harness, normalize_harness

    try:
        eval_harness = normalize_harness(request.harness)
        if request.harness is not None and request.config_file is None:
            check_harness(eval_harness, [eval_agent])
    except ValueError as exc:
        raise EvalPlanError(f"Invalid --harness {request.harness!r}: {exc}") from None
    if eval_harness != "acp" and request.source_env:
        raise EvalPlanError(
            "--harness is for BenchFlow agent rollouts; --source-env runs its own harness"
        )
    output_jobs_dir = request.jobs_dir or "jobs"
    if request.fresh and request.job_name:
        raise EvalPlanError("give --fresh or --job-name, not both")
    if (request.fresh or request.job_name) and request.worker_concurrency:
        raise EvalPlanError(
            "--fresh and --job-name are not supported with --worker-concurrency"
        )
    if request.restart_changed and (request.fresh or request.worker_concurrency):
        # Both start jobs of their own, with no earlier trials to restart.
        other = "--fresh" if request.fresh else "--worker-concurrency"
        raise EvalPlanError(
            f"--restart-changed restarts a named job's earlier trials; {other} "
            "starts new jobs, which have none",
            hint=(
                "drop --restart-changed for a new job, or drop --fresh and name "
                "the job to restart with --job-name"
                if request.fresh
                else "drop --restart-changed: each shard runs a job of its own"
            ),
        )
    if request.fail_under is not None and not 0.0 <= request.fail_under <= 1.0:
        raise EvalPlanError("--fail-under is a pass rate between 0 and 1")
    if request.source_env:
        # vf-eval scores a hosted run as one mean reward, with no trials to
        # count, so these would be ignored; refuse them instead of passing CI.
        ignored = [
            flag
            for flag, value in (
                ("--fail-under", request.fail_under),
                ("--fail-on", request.fail_on),
                ("--summary-out", request.summary_out),
            )
            if value is not None and value != []
        ]
        if ignored:
            raise EvalPlanError(
                f"{', '.join(ignored)} {'is' if len(ignored) == 1 else 'are'} not "
                "supported with --source-env: vf-eval scores the run as one mean "
                "reward, with no trials to count. The run exits 1 when it "
                "errors; its reward is in <jobs-dir>/hosted-env/<run>/result.json."
            )
        # A hosted environment scores with its own verifier, which BenchFlow
        # cannot move into a separate verifier sandbox. Dropping the switch
        # would run unisolated and exit 0: the unsafe direction, so refuse.
        from benchflow.task.verifier_sandbox import normalize_verifier_sandbox

        isolation = [
            flag
            for flag, asked in (
                (
                    "--verifier-sandbox separate",
                    request.verifier_sandbox is not None
                    and normalize_verifier_sandbox(request.verifier_sandbox)
                    == "separate",
                ),
                (
                    "--integrity strict",
                    str(request.integrity or "").strip().lower() == "strict",
                ),
            )
            if asked
        ]
        if isolation:
            raise EvalPlanError(
                f"{' and '.join(isolation)} {'is' if len(isolation) == 1 else 'are'} "
                "not supported with --source-env: the hosted environment scores "
                "the run with its own verifier, which BenchFlow cannot move into "
                "a separate verifier sandbox. Run it without "
                f"{'that flag' if len(isolation) == 1 else 'those flags'}, or run "
                "the tasks with --tasks-dir or --dataset."
            )
    unknown_gates = sorted(set(split_fail_on(request.fail_on)) - set(FAIL_ON_CHOICES))
    if unknown_gates:
        raise EvalPlanError(
            f"--fail-on {', '.join(unknown_gates)}: choose from "
            f"{', '.join(FAIL_ON_CHOICES)}"
        )
    job_name = request.job_name
    if request.fresh:
        job_name = _fresh_job_name(Path(output_jobs_dir))

    # Resolve the optional Environment-plane manifest once and reuse across
    # every source branch (config / source_repo / tasks_dir / source_env).
    eval_env_manifest = None
    if request.state is not None:
        from benchflow._utils.env_registry import resolve_state

        try:
            eval_env_manifest = resolve_state(request.state)
        except (OSError, ValueError) as exc:
            raise EvalPlanError(f"Invalid --state: {exc}") from None
    elif request.environment_manifest is not None:
        from benchflow.environment.manifest import load_manifest

        try:
            eval_env_manifest = load_manifest(request.environment_manifest)
        except (OSError, ValueError) as exc:
            raise EvalPlanError(
                f"Could not load --environment-manifest {request.environment_manifest}: {exc}"
            ) from None

    # Parse + allowlist-validate the C-axis config overlay once (fail fast),
    # mirroring the manifest resolution above. Threaded as typed data from here.
    eval_config_override = None
    if request.config_override is not None:
        from benchflow._utils.config_override import (
            load_config_override,
            validate_overlay,
        )

        try:
            eval_config_override = load_config_override(request.config_override)
            if eval_config_override:
                validate_overlay(eval_config_override)
        except (OSError, ValueError) as exc:
            raise EvalPlanError(f"Invalid --config-override: {exc}") from None

    if (request.publish_hf or request.publish_bucket) and not (
        request.config_file or request.source_env
    ):
        # The job folder the publish packages, as far as it is known before
        # the run: a raw folder would only be refused once the run is spent.
        from benchflow._utils.raw_evidence import raw_evidence_refusal

        jobs = Path(output_jobs_dir)
        refusal = raw_evidence_refusal(jobs / job_name if job_name else jobs)
        if refusal is not None:
            raise EvalPlanError(
                refusal, hint="pass another --jobs-dir or --job-name", exit_code=1
            )
    return EvalPlan(
        request=request,
        eval_agent=eval_agent,
        eval_reasoning_effort=eval_reasoning_effort,
        eval_environment=eval_environment,
        eval_concurrency=eval_concurrency,
        eval_prompts=eval_prompts,
        eval_agent_idle_timeout=eval_agent_idle_timeout,
        eval_usage_tracking=eval_usage_tracking,
        usage_tracking_overridden=usage_tracking_overridden,
        sandbox_user=sandbox_user,
        output_jobs_dir=output_jobs_dir,
        job_name=job_name,
        eval_env_manifest=eval_env_manifest,
        eval_config_override=eval_config_override,
        eval_loop_strategy=eval_loop_strategy,
        parsed_env=parsed_env,
        include_tasks=include_tasks,
        exclude_tasks=exclude_tasks,
        eval_seeds=eval_seeds,
        eval_harness=eval_harness,
    )
