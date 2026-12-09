# Which to use when: BenchFlow, Harbor and other tools

Several open-source tools run AI agents on benchmark tasks in sandboxes. Below is what BenchFlow does and what Harbor does, each with a link to where you can check it, and where other tools fit. Both are Apache-2.0. BenchFlow runs tasks written for Harbor as they are, and `bench export` writes a BenchFlow task in Harbor's layout.

## What BenchFlow does

- Runs tasks in two layouts as they are: its own `task.md`, and the `task.toml` layout that Harbor and Terminal-Bench use (`task.toml`, `instruction.md`, `environment/`, `tests/`, `solution/`). `bench import` converts a `task.toml` task to `task.md`, and `bench export` writes a `task.md` task in the `task.toml` layout, with a report of anything that layout can't hold ([Bring what you have](../evaluate/bring-what-you-have.md)).
- Runs benchmarks from its registry (Terminal-Bench 2.0 and 4.1, SkillsBench, GPQA Diamond, each pinned by a digest per task), from any folder of tasks in a Git repository at a commit, and from a folder on your machine ([Find a benchmark](../evaluate/find-a-benchmark.md)).
- Runs agents over the Agent Client Protocol: Claude Code, Codex, Gemini CLI, OpenCode, Pi and the others `bench agents` lists, each at a version pinned by the release, plus your own agent from a manifest ([Agents and models](../evaluate/agents.md), [Run your own agent](../evaluate/your-own-agent.md)).
- Runs sandboxes on Docker (the default), remote Docker, Daytona, Modal, Apple's container runtime and AgentCore ([Sandboxes](../scale/sandboxes.md)).
- Keeps a record of each attempt: what the agent did, each model call that passes through its model proxy with the settings it carried, the trajectory in ATIF (the Agent Trajectory Interchange Format), and the workspace the agent left, so the attempt can be graded again ([Read the results](../evaluate/read-results.md)).
- Checks the scores: runs a task's reference solution and an empty agent as controls, audits what the agent did to the files its reward depends on, and reports pass@k with intervals over tasks ([Check a benchmark](../audit/check-a-benchmark.md), [Stop reward hacking](../tasks/reward-hacking.md), [Compare runs](../audit/compare-runs.md)).
- Feeds training: groups of rollouts per task with GRPO or leave-one-out advantages, a stream of finished rollouts, token ids and logprobs from a vLLM or SGLang server, branches from a sandbox snapshot, and rows for TRL, verl, SkyRL and Prime-RL and OpenEnv episode records ([Turn benchmark tasks into RL environments](../quickstarts/rl-environments.md), [Connect a trainer](../train/trainer.md)).

It is a command, `bench`, and a Python package, `benchflow`, on PyPI.

## What Harbor does

From Harbor's [README](https://github.com/harbor-framework/harbor) and [docs](https://docs.harborframework.com/llms.txt):

- Harbor is from the creators of Terminal-Bench, and is the official harness for Terminal-Bench 2.0.
- `harbor run` runs a dataset, an agent and a model; Docker by default, and cloud sandboxes such as Daytona and Modal with `--env` ([Quick start](https://docs.harborframework.com/getting-started/quick-start.md)).
- Its tasks are an instruction, an environment and a test script, in the Harbor task format; datasets come from a local folder, a Git repository or Harbor Hub ([Datasets](https://docs.harborframework.com/datasets/datasets.md)).
- It has pre-integrated agents (Claude Code, Codex, Gemini CLI, OpenHands, Terminus-2 and more), agents from the ACP registry, and custom agents ([Pre-integrated agents](https://docs.harborframework.com/agents/pre-integrated-agents.md)).
- Harbor Hub publishes datasets and tasks, keeps uploaded job results and leaderboards, and runs hosted jobs ([Publish](https://docs.harborframework.com/harbor-hub/publish.md), [Hosted Harbor](https://docs.harborframework.com/hosted-harbor/index.md)).
- It records trajectories in ATIF, generates rollouts for RL, and has a relay server that routes sandbox inference to a training-side proxy, and RewardKit for writing verifiers ([Relay server](https://docs.harborframework.com/harbor-serve/relay-server.md), [RewardKit](https://docs.harborframework.com/rewardkit/quick-start.md)).

## Which to use when

| You want to | Use |
|---|---|
| Run Terminal-Bench 2.0 with its official harness, or publish datasets, results and leaderboards on Harbor Hub | Harbor |
| Run Harbor-format tasks, Terminal-Bench among them, as they are, with BenchFlow's record of each attempt and its controls | BenchFlow: `bench run -d terminal-bench@2.0` or `bench run path/to/tasks` ([Evaluate a coding agent on Terminal-Bench](../quickstarts/evaluate-coding-agents.md)) |
| Run an agent that speaks ACP, or a command-line agent through a short bridge | BenchFlow ([Run your own agent](../evaluate/your-own-agent.md)) |
| Turn scored rollouts into GRPO groups, a live stream or trainer rows | BenchFlow ([Turn benchmark tasks into RL environments](../quickstarts/rl-environments.md)) |
| Write a task once and run it in both | either: write it in the `task.toml` layout, or write `task.md` and `bench export` it ([Write a graded benchmark task](../quickstarts/graded-task.md)) |

Results from different harnesses can differ for the same model, because the harness sets the agent's version, its tools, its time limits and the user the agent runs as. Compare scores run with the same harness, and name the harness and its version next to a score you report ([Before you run an eval](../evaluate/before-you-run.md)).

## Other tools

| Tool | What it is | With BenchFlow |
|---|---|---|
| [Inspect AI](https://inspect.aisi.org.uk/) | the UK AI Security Institute's framework for large language model evaluations | `bf.to_inspect_task` writes a BenchFlow scene and rubric as an Inspect task ([Python API](../reference/python.md#to_inspect_task)) |
| [OpenEnv](https://github.com/meta-pytorch/OpenEnv) | an interface library for RL post-training with environments | `bench train convert --format openenv-episodes` writes OpenEnv episode records ([Commands](../reference/commands.md#bench-train-convert)) |
| [verifiers](https://github.com/PrimeIntellect-ai/verifiers) | Prime Intellect's library for RL environments and evaluations | `bench run --source-env` runs a hosted environment ([Commands](../reference/commands.md#bench-run)) |
| TRL, verl, SkyRL, Prime-RL | trainers | `bench train convert` writes their rows; BenchFlow doesn't train ([Connect a trainer](../train/trainer.md)) |
