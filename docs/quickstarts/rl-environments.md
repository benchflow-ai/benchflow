# Turn benchmark tasks into RL environments

For reinforcement learning (RL), a BenchFlow task is an environment and an attempt at it is a rollout. For each rollout BenchFlow starts the task's sandbox, runs an agent that calls your model, scores the result with the task's own tests, and writes the reward with each model call. From a vLLM or SGLang server it also records each call's token ids and logprobs. Below, a model you serve at an OpenAI-compatible endpoint plays Terminal-Bench tasks in groups of rollouts, first from the shell and then from a Python script, and the rollouts become rewards and group advantages for a trainer.

You need Docker, BenchFlow ([Install](../start/install.md)), and your model behind an OpenAI-compatible endpoint.

## Serve your model

The agent calls tools, so the server must accept tool calls. With vLLM, on the machine that runs BenchFlow:

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --served-model-name my-policy --port 8000 \
  --enable-auto-tool-choice --tool-call-parser hermes --api-key dummy-key
```

The model is now `my-policy` at `http://localhost:8000/v1`. BenchFlow's model proxy runs on your machine, takes the agent's calls from the sandbox and forwards them to that address, so the server needs no address the sandbox can reach.

The outputs on this page come from a machine with no GPU: vLLM's CPU image served this model at the same address ([Token ids and logprobs](../train/trainer.md#token-ids-and-logprobs) has the command), with each reply capped at 1,024 tokens (`--override-generation-config '{"max_new_tokens": 1024}'`) so that a small model's calls stay short on a CPU.

## Collect rollouts from the shell

Four rollouts of each of three Terminal-Bench 2.0 tasks, with Pi as the agent that drives your model:

```bash
bench run -d terminal-bench@2.0 -i fix-git,regex-log,log-summary-date-ranges \
  -a pi -m vllm/my-policy --trials 4 --jobs-dir jobs/rl \
  --agent-env BENCHFLOW_PROVIDER_BASE_URL=http://localhost:8000/v1 \
  --agent-env BENCHFLOW_PROVIDER_API_KEY=dummy-key \
  --agent-env BENCHFLOW_CAPTURE_TOKEN_LOGPROBS=1
```

```text
  Setting:   pi-acp (acp; pi-acp 0.0.34, pi-coding-agent 1.0.0) on runtime-vllm-my-policy via my-policy, effort not sent, tasks terminal-bench@2.0, BenchFlow 0.10.5
Job complete: 0/3 (0.0%), mean_reward=0.00, errors=0, idle_timeouts=0, time=2.4min
  ✗ fix-git: reward 0.0 — test_about_file failed: File /app/resources/patch_files/about.md is not in the correct state
  ✗ log-summary-date-ranges: reward 0.0 — test_summary_file_exists failed: File /app/summary.csv does not exist
  ✗ regex-log: reward 0.0 — test_regex_matches_dates failed: Regex file /app/regex.txt does not exist
...
Matrix: 4 jobs (4 repeats), 0/12 trials passed, errors=0 verifier-errors=0
```

`vllm/` tells BenchFlow the model is on your own server ([A model you serve](../evaluate/agents.md#a-model-you-serve)). `--trials 4` runs the task set four times, each repeat a job of its own, so each task gets a group of four rollouts. `BENCHFLOW_CAPTURE_TOKEN_LOGPROBS=1` records the token ids and logprobs of every call.

## Rewards and group advantages

`bench train stream` prints one JSON line per finished rollout; with `--group-size`, it holds a group until all its rollouts are in and adds each one's advantage, the reward minus the group's mean over the group's standard deviation:

```bash
bench train stream jobs/rl/pi-acp --no-follow --group-size 4 --group-by task,agent,model
```

```text
bench train stream: 8 rollouts streamed; 1 group withheld (4 rollouts), --withheld FILE writes them with the reason
```

Each line on stdout is one rollout (`benchflow.rollout-stream.v1`), with its `task`, `rollout_path`, `reward`, `advantage` and `token_capture`. A group reaches the trainer whole or not at all. Here the `regex-log` group was held back, and `--withheld withheld.jsonl` says why: `tokens: 3 of 4 rollouts have a token sequence; regex-log__4b90f955 has none (prompt of call 1 does not extend the previous call's tokens)`. One rollout's second prompt didn't start with the tokens of its first call, so it can't be trained on tokens, and the group is withheld rather than trained on three of its four rollouts.

A model of half a billion parameters solved none of the tasks: every reward is 0, so every advantage in the two groups that came through is 0 too, and those groups give a trainer nothing to learn from. With your own policy, pick tasks it sometimes solves (below).

Without `--no-follow` it keeps reading while the job runs, for a trainer that learns as rollouts finish. For a fixed set of rollouts, `bench train convert` writes the same groups as rows, and `bench train token-coverage` says which rollouts carry complete token ids and logprobs:

```bash
bench train convert jobs/rl/pi-acp --out rows/rl.jsonl --group-advantage grpo --group-by task,agent,model
bench train token-coverage jobs/rl/pi-acp
```

```text
Converted 12 row(s) from 12 rollout(s) -> rows/rl.jsonl
Groups (grpo, by task,agent,model): 3; 0 unscored rollout(s) left out of every baseline.
yes  fix-git__ecaa9a7c [vllm]: 1/1 calls complete, 0/0 prompts extend the previous call
yes  log-summary-date-ranges__946ed182 [vllm]: 2/2 calls complete, 1/1 prompts extend the previous call
...
no   regex-log__4b90f955 [vllm]: 2/2 calls complete, 0/1 prompts extend the previous call
...
11 of 12 rollouts are training-grade (complete token ids and logprobs, token-in/token-out)
```

## From Python

The same loop as a script. `bf.resolve_source` downloads each task at the commit the registry pins, each `bf.RolloutConfig` is one rollout, and `bf.run_batch` runs them four at a time. Save it as `rollouts.py`:

```python
"""Four rollouts of each of three Terminal-Bench tasks from a model you serve, with rewards and group advantages."""
from collections import defaultdict
from statistics import mean, stdev

import benchflow as bf

REPO, COMMIT = "laude-institute/terminal-bench-2", "69671fbaac6d67a7ef0dfec016cc38a64ef7a77c"  # Terminal-Bench 2.0
TASKS = ["fix-git", "regex-log", "log-summary-date-ranges"]
GROUP = 4
POLICY = {
    "BENCHFLOW_PROVIDER_BASE_URL": "http://localhost:8000/v1",
    "BENCHFLOW_PROVIDER_API_KEY": "dummy-key",
    "BENCHFLOW_CAPTURE_TOKEN_LOGPROBS": "1",
}

configs = [
    bf.RolloutConfig(task_path=bf.resolve_source(REPO, path=task, ref=COMMIT), agent="pi-acp",
                     model="vllm/my-policy", agent_env=POLICY, jobs_dir="jobs/rl-python")
    for task in TASKS
    for _ in range(GROUP)
]
results = bf.run_batch(configs, concurrency=4)

groups = defaultdict(list)
for result in results:
    if result.reward is not None:  # unscored: left out of its group, never counted as 0
        groups[result.task_name].append(result)
for task, group in groups.items():
    rewards = [r.reward for r in group]
    mu, sd = mean(rewards), stdev(rewards) if len(rewards) > 1 else 0.0
    for r in group:
        print(f"{task:24} reward {r.reward:.1f}  advantage {(r.reward - mu) / (sd + 1e-4):+.2f}  {r.rollout_dir}")
```

```bash
uv run --python 3.12 --with 'benchflow==0.10.5' python rollouts.py
```

```text
fix-git                  reward 0.0  advantage +0.00  jobs/rl-python/2026-12-09__10-45-20/fix-git__527c0647
fix-git                  reward 0.0  advantage +0.00  jobs/rl-python/2026-12-09__10-45-20/fix-git__3d73ea69
...
regex-log                reward 0.0  advantage +0.00  jobs/rl-python/2026-12-09__10-45-20/regex-log__24cbf035
...
log-summary-date-ranges  reward 0.0  advantage +0.00  jobs/rl-python/2026-12-09__10-45-20/log-summary-date-ranges__e3f8b962
```

`uv run` gives the script a Python with BenchFlow 0.10.5; any environment where `import benchflow` works will do. Each `result` is the rollout's `RolloutResult`: `reward` is None when the verifier never scored it, and such a rollout is left out of its group, never counted as 0. `rollout_dir` holds its files: `trajectory/llm_trajectory.jsonl` has each model call, with `metadata.token_capture` holding its token ids and logprobs.

## Science tasks

The same loop runs on science tasks. `terminal-bench-science@0.1` in BenchFlow's registry is [Terminal-Bench-Science](https://www.terminal-bench-science.ai/) v0.1.0: 70 research tasks written and reviewed by domain experts, each with a Docker environment, a reference solution and tests that write the reward. They cover the physical sciences (astronomy, physics, chemistry, materials science), the life sciences (biology, medicine, neuroscience, ecology), the earth sciences, engineering and mathematics. Four rollouts of one astronomy task:

```bash
bench run -d terminal-bench-science@0.1 -i 3x2pt-inference \
  -a pi -m vllm/my-policy --trials 4 --jobs-dir jobs/rl-science \
  --agent-env BENCHFLOW_PROVIDER_BASE_URL=http://localhost:8000/v1 \
  --agent-env BENCHFLOW_PROVIDER_API_KEY=dummy-key \
  --agent-env BENCHFLOW_CAPTURE_TOKEN_LOGPROBS=1
```

BenchFlow fetches the release at its pinned commit and checks each task against its digest before it runs. The first run downloads the whole release, about 3.2 GB of task files, before any image builds, even when `-i` picks one task; later runs reuse it. These are long research tasks: the agent's limit is up to 8 hours per task, many images are large, and a small policy will solve few of them, so start with the oracle (`--agent oracle`) to check your sandbox, and with a model that solves some tasks some of the time. `gpqa-diamond@1.0` (198 multiple-choice science questions) is a short, single-answer alternative. [Feynman-0 Flash](https://www.benchflow.ai/feynman) was trained with agentic RL on physics research tasks and evaluated on Terminal-Bench-Science through BenchFlow.

## Hand the rollouts to a trainer

- A trainer that learns from rollouts as they finish reads `bench train stream` or `bf.stream_rollouts(job_dir, group_size=4)` ([Connect a trainer](../train/trainer.md)).
- `bench train convert --format` writes rows for TRL (`trl-sft`), verl (`verl-sft`), SkyRL (`skyrl-sft`) and Prime-RL (`prime-sft`), and OpenEnv episode records (`openenv-episodes`) ([Export training data](../train/export.md)).
- A group helps only when its rewards differ. If every rollout of a task passes, or every one fails, its advantages are all 0: pick tasks your policy sometimes solves, or give partial credit ([BenchFlow as an RL environment](../train/environment.md#rewards-and-advantages)).
- To give every child of a group the same start, branch from a sandbox snapshot: [Branch a rollout at a checkpoint](../train/environment.md#branch-a-rollout-at-a-checkpoint).
