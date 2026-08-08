---
name: bff-run
description: Launch or repeat local BenchFlow Fast mounted evaluations with the correct Agent, model, authentication, and provider routing. Use for BFF runs against an existing task directory, especially experiments under sci-eval with OpenCode, Codex ACP, or Claude Code ACP.
---

# Run BFF

Run from the `benchflow-fast` repository root. Use a direct absolute task path and a new absolute jobs directory for every rollout. Never add, pass, print, or override API-key variables on the command line. Start the rollout directly; do not run a separate credential preflight unless the user explicitly requests one. Treat the rollout's first provider request as the credential check and report authentication failures from the rollout.

Start from this template:

```bash
uv run bff eval run \
  --tasks-dir <absolute-task-dir> \
  --agent <agent> \
  --model <model> \
  --sandbox apple-container \
  --runtime-image benchflow-fast-acp:dev \
  --skill-mode with-skill \
  --jobs-dir <absolute-independent-jobs-dir>
```

Select the Agent and routing before running:

| Requested harness | Arguments | Authentication and routing |
|---|---|---|
| OpenCode + DeepSeek | `--agent opencode --model deepseek/deepseek-v4-flash --agent-env BENCHFLOW_PROVIDER_NAME=litellm` | Inherit the existing provider credential from the login shell; never pass the key. |
| Codex | `--agent codex-acp --model <codex-model>` | Use the existing Codex OAuth login. Never add `BENCHFLOW_PROVIDER_NAME=litellm`, provider keys, or base-URL overrides. |
| Claude Code + GLM (default) | `--agent claude-agent-acp --model glm/glm-5.2 --reasoning-effort max --agent-env BENCHFLOW_PROVIDER_NAME=litellm` | Inherit the existing GLM credential from the login shell; never pass the key. BFF routes GLM through the Anthropic endpoint used by the coding plan. |
| Claude Code + another model | `--agent claude-agent-acp --model <claude-model>` | Use only when the user explicitly selects another model, then choose its matching native or LiteLLM routing. Do not assume Claude subscription routing for GLM. |

When Claude Code is requested without a model, default to the Claude Code + GLM row above. Use the user-selected model when one is specified; do not reuse a model from another Agent. Default to the highest supported reasoning effort unless the experiment specifies another value. Omit `--skill-mode with-skill` only for a requested no-skill run.

Do not copy the expanded `GLM_*`, `ANTHROPIC_*`, or `BENCHFLOW_PROVIDER_*` values recorded in a rollout's `config.json` into the command. They are derived or inherited routing state; the Claude Code + GLM command should explicitly add only `BENCHFLOW_PROVIDER_NAME=litellm`.

For repeats, run the command separately with a new `--jobs-dir`; do not introduce a matrix, parent-directory filtering, or extra environment variables unless explicitly requested. Report the exact command, artifact root, runtime image, and outcome.
