# Evaluate a coding agent on Terminal-Bench

Run Claude Code, Codex and Gemini CLI on the same Terminal-Bench tasks, each attempt in a fresh Docker sandbox. The task's own tests score every attempt, and BenchFlow keeps the whole rollout: what the agent did, each model call, and the workspace it left. Then run your own command-line agent on the same tasks and put its pass rate next to theirs.

You need Docker, [uv](https://docs.astral.sh/uv/getting-started/installation/), and a login or API key for each agent you run. BenchFlow installs each agent inside the sandbox, at a version pinned by the release, so the agents don't need to be installed on your machine.

## Install BenchFlow

```bash
uv tool install --python 3.12 'benchflow==0.10.5' \
  --constraints https://raw.githubusercontent.com/benchflow-ai/benchflow/v0.10.5/constraints.txt
bench doctor
```

`bench doctor` checks Docker and lists the agent logins it finds ([Install](../start/install.md)).

## Check the tasks with their reference solutions

Terminal-Bench 2.0 is in BenchFlow's registry, pinned to one commit of its repository with a digest per task; `bench hub show terminal-bench@2.0` lists its 89 tasks. Score three of them with their reference solutions first. The `oracle` agent runs each task's reference solution and needs no model:

```bash
bench run -d terminal-bench@2.0 -i fix-git,regex-log,log-summary-date-ranges -a oracle --jobs-dir jobs/tb-oracle
```

```text
[PASS] fix-git (reward=1.00, tools=0)
[PASS] log-summary-date-ranges (reward=1.00, tools=0)
[PASS] regex-log (reward=1.00, tools=0)
Job complete: 3/3 (100.0%), mean_reward=1.00, errors=0, idle_timeouts=0, time=1.5min
Task                     Outcome  Reward  Cost  Tokens    Time
fix-git                  passed        1  $0         —     25s
log-summary-date-ranges  passed        1  $0         —     41s
regex-log                passed        1  $0         —  1m 31s
```

A task whose reference solution fails tells you nothing about an agent, so leave such tasks out. Before you report a score on the whole benchmark, run the oracle over every task you use ([Check a benchmark](../audit/check-a-benchmark.md)).

## Log in to each agent

| Agent | `-a` | Login or key |
|---|---|---|
| Claude Code | `claude` | `export CLAUDE_CODE_OAUTH_TOKEN=...` (from `claude setup-token`, with a Claude subscription), or `export ANTHROPIC_API_KEY=...` |
| Codex | `codex` | `codex login` on this machine (a ChatGPT login), or `export OPENAI_API_KEY=...` |
| Gemini CLI | `gemini` | `export GEMINI_API_KEY=...` (Google AI Studio) |

`claude setup-token` and `codex login` are the agents' own commands, so they need Claude Code or the Codex CLI on your machine once; an API key needs neither. Run `bench doctor` again to see which logins it found.

## Run the three agents on the same tasks

Each command runs one agent on the three tasks, three times each (`--trials 3`), and keeps each attempt's final workspace (`--save-outputs`):

```bash
bench run -d terminal-bench@2.0 -i fix-git,regex-log,log-summary-date-ranges \
  -a claude -m sonnet --trials 3 --save-outputs --jobs-dir jobs/tb/claude
bench run -d terminal-bench@2.0 -i fix-git,regex-log,log-summary-date-ranges \
  -a codex -m gpt-6-astra --trials 3 --save-outputs --jobs-dir jobs/tb/codex
bench run -d terminal-bench@2.0 -i fix-git,regex-log,log-summary-date-ranges \
  -a gemini -m gemini-3.5-flash-lite --trials 3 --save-outputs --jobs-dir jobs/tb/gemini
```

Each repeat prints a summary, and the run ends with a line for all of them. Claude Code's:

```text
  Setting:   claude-agent-acp (acp; claude-agent-acp 0.81.2, claude-code 2.1.316) on claude-sonnet-5-5, effort default, tasks terminal-bench@2.0, BenchFlow 0.10.5
Job complete: 2/3 (66.7%), mean_reward=0.67, errors=0, idle_timeouts=0, time=2.0min
  ✗ fix-git: reward 0.0 — test_about_file failed: File /app/resources/patch_files/about.md is not in the correct state
Task                     Outcome  Reward  Cost      Tokens    Time
fix-git                  failed        0  ~$0.0225  85,751  1m 04s
log-summary-date-ranges  passed        1  ~$0.0238  73,597  1m 04s
regex-log                passed        1  ~$0.0502  94,966  2m 00s
...
Matrix: 3 jobs (3 repeats), 6/9 trials passed, errors=0 verifier-errors=0
```

`-j N` sets how many attempts run at once (4 by default). `-m` takes the model in the agent's own naming; [Agents and models](../evaluate/agents.md) lists the agents, their models, and how to run any of them on a model from another provider or on one you serve. Running the same command again resumes the job; `--fresh` starts a new one.

## Compare the scores

`bench eval metrics` reads every repeat of one agent:

```bash
bench eval metrics jobs/tb/claude/claude-agent-acp --k 1 --k 3
bench eval metrics jobs/tb/codex/codex-acp --k 1 --k 3
```

```text
│ Setting                    │ claude-agent-acp (acp; claude-agent-acp 0.81.2, claude-code 2.1.316) on       │
│                            │ claude-sonnet-5-5, effort default, tasks terminal-bench@2.0, BenchFlow 0.10.5 │
│ Score                      │ 66.7% (6 of 9 trials); 95% interval 15.9% to 95.5%, clustered by task         │
│ pass@1                     │ 66.7% · pass^1 66.7% (3 tasks)                                                │
│ pass@3                     │ 66.7% · pass^3 66.7% (3 tasks)                                                │
Passed: log-summary-date-ranges, regex-log
Failed: fix-git
...
│ Setting                    │ codex-acp (acp; codex-acp 2.0.1, codex 0.159.3) on gpt-6-astra, effort low,   │
│ Score                      │ 100.0% (9 of 9 trials); 95% interval 43.8% to 100.0%, clustered by task       │
│ pass@1                     │ 100.0% · pass^1 100.0% (3 tasks)                                              │
│ pass@3                     │ 100.0% · pass^3 100.0% (3 tasks)                                              │
Passed: fix-git, log-summary-date-ranges, regex-log
```

Here Claude Code on Sonnet failed `fix-git` in all three tries and passed the other two tasks every time; Codex passed all nine, at its default effort, `low` (`-e high` raises it). pass@1 is the share of attempts that pass, and pass@3 the chance that at least one of three passes. The intervals are wide because three tasks are enough to try the setup and too few to rank agents: before you compare two scores, read [Compare runs](../audit/compare-runs.md).

## What each rollout keeps

Each attempt has a folder under its job:

```text
jobs/tb/claude/claude-agent-acp/
├── trial-01/2026-12-09__10-10-45/      the first repeat: one job
│   ├── fix-git__214fca5b/              one rollout
│   ├── log-summary-date-ranges__.../
│   └── regex-log__32e6697c/
├── trial-02/...
└── trial-03/...
```

| File | What it holds |
|---|---|
| `result.json` | the reward, the outcome, tokens, cost and any error |
| `trajectory/acp_trajectory.jsonl` | what the agent did: its messages and every tool call |
| `trajectory/model-calls.jsonl` | each model call, with its model, tokens and timing: from BenchFlow's model proxy, or from the agent's own log when it runs on a subscription login |
| `trajectory/llm_trajectory.jsonl` | each call's request and response, when it went through the proxy (an API key, or a model you serve) |
| `trainer/atif.json` | the trajectory in ATIF, for tools that read it |
| `verifier/test-stdout.txt` | what the task's tests printed |

`bench results jobs/tb/claude` lists the jobs with their scores, `bench view` opens a rollout in the browser, and [Read the results](../evaluate/read-results.md) goes through every file.

## Run your own command-line agent on the same tasks

BenchFlow talks to agents over the [Agent Client Protocol](https://agentclientprotocol.com) (ACP). An agent that is a command-line program, run as `myagent "<task>"`, needs a short bridge: a manifest that installs the program in the sandbox and an ACP server that runs it once per task. Write the manifest into a folder of agents:

```bash
mkdir -p my-agents/myagent
cat > my-agents/myagent/manifest.toml <<'EOF'
contract_version = "1.0"
name = "myagent"
description = "A command-line agent, run as: myagent \"<task>\""
api_protocol = "openai-completions"
launch_cmd = "python3 /opt/myagent/bridge.py"
install_cmd = '''
set -e
command -v python3 >/dev/null || { apt-get update -qq && apt-get install -y -qq python3; }
mkdir -p /opt/myagent
# A stand-in for your agent: replace this file with your agent's install command
# (pip install, npm install -g, a download), so that `myagent` is on the PATH.
cat > /usr/local/bin/myagent <<'PY'
#!/usr/bin/env python3
"""myagent "<task>": asks the model for bash commands and runs them until it stops asking."""
import json, os, subprocess, sys, urllib.request

URL = os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions"
BASH = {"type": "function", "function": {"name": "bash", "description": "Run a bash command.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}
messages = [{"role": "system", "content": "Do the task with the bash tool. When it is done, reply without a tool call."},
            {"role": "user", "content": sys.argv[1]}]
for _ in range(30):
    body = json.dumps({"model": os.environ["MYAGENT_MODEL"], "messages": messages, "tools": [BASH]}).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json",
                                                 "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
    reply = json.load(urllib.request.urlopen(request, timeout=300))["choices"][0]["message"]
    reply.pop("reasoning_content", None)
    messages.append(reply)
    if not reply.get("tool_calls"):
        break
    for call in reply["tool_calls"]:
        command = json.loads(call["function"]["arguments"])["command"]
        print("$", command, flush=True)
        done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=300)
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": (done.stdout + done.stderr)[-10000:]})
PY
chmod 755 /usr/local/bin/myagent
# The bridge: an ACP server that runs `myagent "<task>"` once per prompt, in the task's folder.
cat > /opt/myagent/bridge.py <<'PY'
import json, os, subprocess, sys

def send(message):
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
    sys.stdout.flush()

def update(session, body):
    send({"method": "session/update", "params": {"sessionId": session, "update": body}})

cwd, runs = os.getcwd(), 0
for line in sys.stdin:
    request = json.loads(line)
    method, rid, params = request.get("method"), request.get("id"), request.get("params") or {}
    if method == "initialize":
        send({"id": rid, "result": {"protocolVersion": 1, "agentCapabilities": {}}})
    elif method == "session/new":
        cwd = params.get("cwd") or cwd
        send({"id": rid, "result": {"sessionId": "session-1"}})
    elif method == "session/prompt":
        task = "\n".join(b.get("text", "") for b in params.get("prompt", []) if b.get("type") == "text")
        runs += 1
        call = f"myagent-{runs}"
        update(params["sessionId"], {"sessionUpdate": "tool_call", "toolCallId": call,
                                     "title": "myagent <task>", "kind": "execute", "status": "in_progress"})
        done = subprocess.run(["myagent", task], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        sys.stderr.write(done.stdout)  # stdout carries ACP only
        update(params["sessionId"], {"sessionUpdate": "tool_call_update", "toolCallId": call,
                                     "status": "completed" if done.returncode == 0 else "failed",
                                     "content": [{"type": "content", "content": {"type": "text", "text": done.stdout[-10000:]}}]})
        send({"id": rid, "result": {"stopReason": "end_turn"}})
    elif rid is not None:
        send({"id": rid, "result": {}})
PY
'''

# BenchFlow's model proxy, under the names your agent reads: every model call goes through it and is recorded.
[env_mapping]
BENCHFLOW_PROVIDER_BASE_URL = "OPENAI_BASE_URL"
BENCHFLOW_PROVIDER_API_KEY = "OPENAI_API_KEY"
BENCHFLOW_PROVIDER_MODEL = "MYAGENT_MODEL"
EOF
export BENCHFLOW_AGENTS_DIR=$PWD/my-agents
bench agents myagent
```

```text
myagent
  Description: A command-line agent, run as: myagent "<task>"
  Protocol:    acp
  Launch:      python3 /opt/myagent/bridge.py
  Requires:    (none)
```

- `install_cmd` runs as root in the sandbox before the agent starts. Its stand-in `myagent` is a small agent that asks the model for bash commands; replace that part with your agent's own install, so that `myagent` is on the PATH.
- `launch_cmd` starts the bridge, which speaks ACP on its standard input and output. For each task it runs `myagent "<task>"` in the task's folder, sends its output to standard error, and reports the run as one tool call.
- `[env_mapping]` hands your agent BenchFlow's model proxy under the names it reads, here `OPENAI_BASE_URL`, `OPENAI_API_KEY` and `MYAGENT_MODEL`. Its model calls then go through the proxy, which counts their tokens and cost and records each call, and `-m` can name a model from any provider BenchFlow knows.

Then run it like the others, here on DeepSeek's model through DeepSeek's own API:

```bash
export DEEPSEEK_API_KEY=...
bench run -d terminal-bench@2.0 -i fix-git,regex-log,log-summary-date-ranges \
  -a myagent -m deepseek/deepseek-flash --trials 3 --save-outputs --jobs-dir jobs/tb/myagent
```

```text
  Setting:   myagent (acp) on runtime-deepseek-deepseek-flash via deepseek-flash, effort not sent, tasks terminal-bench@2.0, BenchFlow 0.10.5
Job complete: 3/3 (100.0%), mean_reward=1.00, errors=0, idle_timeouts=0, time=4.0min
Task                     Outcome  Reward  Cost      Tokens    Time
fix-git                  passed        1  ~$0.0056  68,316  1m 06s
log-summary-date-ranges  passed        1  ~$0.0038  32,093     57s
regex-log                passed        1  ~$0.0186  77,117  3m 58s
...
Matrix: 3 jobs (3 repeats), 9/9 trials passed, errors=0 verifier-errors=0
```

The stand-in passed all nine tries. Because its calls went through BenchFlow's proxy, each rollout also has `trajectory/llm_trajectory.jsonl` and a cost. [Run your own agent](../evaluate/your-own-agent.md) lists every manifest key, and shows an agent that speaks ACP itself.

## Next

- Run all 89 tasks of Terminal-Bench 2.0, or the 66 of Terminal-Bench 4.1 (`-d terminal-bench@4.1`): [Run a benchmark](../evaluate/run-a-benchmark.md). On Docker a full Terminal-Bench run's images take over 100 GB of disk; [Sandboxes](../scale/sandboxes.md) covers cloud sandboxes.
- Run tasks in the `task.toml` layout Terminal-Bench uses, or a folder of tasks from any Git repository: [Bring what you have](../evaluate/bring-what-you-have.md).
- Settle the settings that change a score before a run you'll publish: [Before you run an eval](../evaluate/before-you-run.md).
