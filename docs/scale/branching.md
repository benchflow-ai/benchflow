# Checkpoints and branches

> Needs BenchFlow `0.10.5`. Every command and output on this page comes from one run of 0.10.5 on Ubuntu 24.04 with Docker 29.1.3, on 8 December 2026. Long and repeated lines are cut, marked `...`.
>
> **Since:** Docker sandbox snapshots and rollout branching (`Rollout.branch` in Python) came in 0.5.0 (June 2026). `bench branch`, `bench eval branches`, `--checkpoints` and `bench eval resume` came in 0.9.1 (November 2026), `bench resume` in 0.10.1 and `--secrets-file` in 0.10.5.

A **checkpoint** is a snapshot of the sandbox, taken after a prompt. On Docker it is an image made from the sandbox's container, holding every file the agent wrote.

A **branch** starts two or more **children** from one checkpoint. Each child gets its own sandbox made from the snapshot, its own prompt, and its own score from the task's verifier. The children's rewards differ only in what happened after the checkpoint.

**Resume** is something else. It finishes a stopped job by running the trials that have no result again, from the start. It doesn't use checkpoints.

The example builds a task that asks for a three-line file. A run sends two prompts and keeps a checkpoint after each. Then two children start from the state after the first prompt: one is told to finish, the other to stop early. One scores 1, the other 0.

## 1. A small task

The task asks for `/app/fruit.txt` with three lines. Its test writes 1 when the file holds exactly those lines, and 0 otherwise:

```bash
mkdir -p tasks/fruit-list/environment tasks/fruit-list/verifier tasks/fruit-list/oracle
cd tasks/fruit-list
cat > task.md <<'EOF'
---
schema_version: "1.3"
agent:
  timeout_sec: 300
verifier:
  timeout_sec: 60
---
Make /app/fruit.txt hold exactly three lines, in this order: apple, banana, cherry.
EOF
cat > environment/Dockerfile <<'EOF'
FROM ubuntu:24.04
WORKDIR /app
EOF
cat > verifier/test.sh <<'EOF'
#!/bin/bash
want=$(printf 'apple\nbanana\ncherry')
if [ "$(cat /app/fruit.txt 2>/dev/null)" = "$want" ]; then echo 1; else echo 0; fi > /logs/verifier/reward.txt
EOF
cat > oracle/solve.sh <<'EOF'
#!/bin/bash
printf 'apple\nbanana\ncherry\n' > /app/fruit.txt
EOF
chmod +x verifier/test.sh oracle/solve.sh
cd ../..
bench check tasks/fruit-list
bench run tasks/fruit-list -a oracle --jobs-dir jobs/oracle
```

```text
✓ fruit-list — valid (structural)
...
[fruit-list] Oracle mode: running oracle solve.sh
[fruit-list] Running verifier...
[fruit-list] Rewards: {'reward': 1.0}
[PASS] fruit-list (reward=1.00, tools=0)
```

The reference solution passes, so the test works.

## 2. A key for the agent

The example runs Claude Code (`claude-agent-acp`) on DeepSeek's own API (`-m deepseek/deepseek-flash`). `--secrets-file` reads the key from a file, so it never sits in your shell's environment. The file must be yours and readable only by you, in a folder only you can open:

```bash
mkdir -p ~/.config/benchflow && chmod 700 ~/.config/benchflow
# put the line DEEPSEEK_API_KEY=... in ~/.config/benchflow/deepseek.env, then:
chmod 600 ~/.config/benchflow/deepseek.env
```

A file in a folder others can open is refused before anything starts:

```text
Error: Invalid value for --secrets-file: --secrets-file needs a regular file you own with no group or other permissions, in a directory you own with mode 0700.
```

## 3. A run that keeps checkpoints

`--prompt` sends prompts in order, each as its own turn. `--checkpoints every-prompt` keeps a snapshot after each one:

```bash
bench run tasks/fruit-list -a claude-agent-acp -m deepseek/deepseek-flash \
  --secrets-file ~/.config/benchflow/deepseek.env \
  --prompt "Create /app/fruit.txt with one line: apple" \
  --prompt "Make /app/fruit.txt hold exactly three lines, in this order: apple, banana, cherry." \
  --checkpoints every-prompt --jobs-dir jobs/run
```

```text
...
[fruit-list] Prompt 1/1: Create /app/fruit.txt with one line: apple...
[fruit-list]   → end_turn, 1 total tool calls
[fruit-list] Snapshot created: bf-snap-fruit-list-5c5757539151 (sha256:2285b745...); 0 credential file(s) kept out of it
[fruit-list] [Step] scene-0-turn-1-agent scene=default role=agent
[fruit-list] Prompt 1/1: Make /app/fruit.txt hold exactly three lines, in this order: apple, banana, cher...
[fruit-list]   → end_turn, 2 total tool calls
[fruit-list] Snapshot created: bf-snap-fruit-list-c67b19ae408e (sha256:17ad632a...); 0 credential file(s) kept out of it
[fruit-list] Process terminated
[fruit-list] Running verifier...
[fruit-list] Rewards: {'reward': 1.0}
[PASS] fruit-list (reward=1.00, tools=2)
...
Task        Outcome  Reward  Cost      Tokens    Time
fruit-list  passed        1  ~$0.0041  44,978  3m 26s
...
Results: jobs/run/2026-12-08__09-22-24/
```

The log numbers both prompts `Prompt 1/1`. The trial is scored as usual, and its checkpoints are listed in its `checkpoints.json`:

```bash
cat jobs/run/2026-12-08__09-22-24/fruit-list__c47602cb/checkpoints.json
```

```text
{
  "schema_version": 1,
  "kind": "benchflow-checkpoints",
  "rollout": "fruit-list__c47602cb",
  "policy": {
    "every": true,
    "after": [],
    "keep": 3
  },
  "checkpoints": [
    {
      "id": "prompt:1",
      "after_prompt": 1,
      ...
      "agent_session_id": "c15cbba3-13d0-4adb-a4c8-3a8e2b0d024e",
      "provider": "docker",
      "ref": "bf-snap-fruit-list-5c5757539151",
      "created_at": "2026-12-08T09:25:04.400408+00:00",
      "seconds": 11.147,
      "status": "kept",
      "error": null,
      ...
    },
    {
      "id": "prompt:2",
      "after_prompt": 2,
      ...
      "ref": "bf-snap-fruit-list-c67b19ae408e",
      ...
```

Each checkpoint took about 11 seconds. `ref` names a Docker image on this machine:

```bash
docker images --format '{{.Repository}}:{{.Tag}}  {{.Size}}' | grep -i snap
```

```text
bf-snap-fruit-list-c67b19ae408e:latest  2.16GB
bf-snap-fruit-list-5c5757539151:latest  2.16GB
```

Each image holds the whole sandbox, the installed agent included, so each lists at 2.16 GB. They share their lower layers: later in the run, `docker system df` put nine images, six of them checkpoints, at 4.3 GB in all.

## 4. Fork from a checkpoint

`--from-checkpoint` takes the trial folder. `--checkpoint prompt:1` picks the state after the first prompt, when the file holds only `apple`. Each `--child` has a label and a prompt:

```bash
bench branch --tasks-dir tasks/fruit-list \
  --from-checkpoint jobs/run/2026-12-08__09-22-24/fruit-list__c47602cb --checkpoint prompt:1 \
  --secrets-file ~/.config/benchflow/deepseek.env \
  --child "label=finish,prompt=Add two lines to /app/fruit.txt: banana, then cherry." \
  --child "label=stop-early,prompt=Add one line to /app/fruit.txt: banana. Do nothing else." \
  --jobs-dir jobs/branch
```

```text
[1/1] fruit-list: claude-agent-acp on docker, 2 children from checkpoint prompt:1 of fruit-list__c47602cb
...
Sandbox from a branch snapshot: setup commands not re-run
Snapshot restored: bf-snap-fruit-list-5c5757539151 -> n1-95815613-main-restored-c702b23d (...)
...
Prompt 1/1: Add two lines to /app/fruit.txt: banana, then cherry....
  → end_turn, 2 total tool calls
...
Rewards: {'reward': 1.0}
...
Prompt 1/1: Add one line to /app/fruit.txt: banana. Do nothing else....
  → end_turn, 2 total tool calls
...
Rewards: {'reward': 0.0}
...
            Branches: jobs/branch/branch-20261208-092554
┏━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━┓
┃ Task       ┃ Child      ┃ From       ┃ Status ┃ Reward ┃ Source   ┃
┡━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━┩
│ fruit-list │ finish     │ checkpoint │ scored │ 1      │ verifier │
│ fruit-list │ stop-early │ checkpoint │ scored │ 0      │ verifier │
└────────────┴────────────┴────────────┴────────┴────────┴──────────┘
...
fruit-list: V = 0.5, fork completed, parent skipped
```

What happened:

- The agent and the model came from the checkpoint's run, so the command doesn't name them.
- Each child ran in its own sandbox, made from the image `bf-snap-fruit-list-5c5757539151`. The task's setup commands didn't run again.
- `finish` only added two lines and passed, so `apple` was already in the file: the child started from the checkpoint, not from an empty sandbox.
- `stop-early` left two lines and scored 0.
- `V` is the mean reward of the children. `parent skipped` means the original run didn't go on: with `--from-checkpoint`, only the children run.

## 5. Read the branches

`bench eval branches` reads a job folder, or one trial folder, and prints every fork and child:

```bash
bench eval branches jobs/branch/branch-20261208-092554
```

```text
         fruit-list__ac696a3c: 1 fork(s)
┏━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━┓
┃ Fork     ┃ Child      ┃ Status ┃ Reward ┃ Adv. ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━┩
│ a6be9a2f │ finish     │ scored │ 1      │ 0.5  │
│ a6be9a2f │ stop-early │ scored │ 0      │ -0.5 │
└──────────┴────────────┴────────┴────────┴──────┘
             Cost per child (~ = estimate at list price)
┏━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━┳━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━┓
┃ Fork     ┃ Child      ┃     In ┃ Out ┃  Cache ┃    USD ┃ Sandbox-s ┃
┡━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━╇━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━┩
│ a6be9a2f │ finish     │ 11,269 │ 368 │ 21,888 │ 0.0043 │        64 │
│ a6be9a2f │ stop-early │ 11,273 │ 136 │ 21,632 │ 0.0039 │       102 │
└──────────┴────────────┴────────┴─────┴────────┴────────┴───────────┘
Totals: 66,566 tokens (in 22,542 · out 504 · cache read 43,520 · cache write 0); USD 0.0082 reported; ...; 279 sandbox-s; per scored child (2): USD 0.0041, 139 sandbox-s.
```

`Adv.` is the child's advantage: its reward minus `V`. `--json` prints the same as JSON.

The trial folder has a trial's usual files, plus the fork:

```bash
find jobs/branch/branch-20261208-092554 -maxdepth 4 -not -path '*/agent/*' -not -path '*/verifier/*' -not -path '*/artifacts/*' | sort | head -60
```

```text
...
jobs/branch/branch-20261208-092554/fruit-list__ac696a3c/branches/a6be9a2f156c42fd92ff36b5e3ef5ed2
jobs/branch/branch-20261208-092554/fruit-list__ac696a3c/branches/a6be9a2f156c42fd92ff36b5e3ef5ed2/children
jobs/branch/branch-20261208-092554/fruit-list__ac696a3c/branches/a6be9a2f156c42fd92ff36b5e3ef5ed2/labels.json
jobs/branch/branch-20261208-092554/fruit-list__ac696a3c/checkpoint_source.json
...
jobs/branch/branch-20261208-092554/fruit-list__ac696a3c/tree.json
...
```

- `checkpoint_source.json` names the trial and the checkpoint the fork started from.
- `tree.json` holds every step as a node, and the fork: its snapshot, its children, their rewards and `V`.
- `children/n1` and `children/n2` each hold a child's own `result.json`, `prompts.json`, `trajectory/`, `verifier/` and `integrity/`.
- `labels.json` maps each label to its folder:

```text
{
  "kind": "benchflow-branch-labels",
  "fork_id": "a6be9a2f156c42fd92ff36b5e3ef5ed2",
  "children": [
    {
      "label": "finish",
      "node_id": "n1",
      "folder": "n1",
      "status": "scored",
      "reward": 1.0
    },
    {
      "label": "stop-early",
      "node_id": "n2",
      "folder": "n2",
      "status": "scored",
      "reward": 0.0
    }
  ]
}
```

## 6. Fork during a run

`bench branch` can also run the first prompts and fork in one command. `--checkpoint-after-prompt 1` forks after the first prompt, and `@instruction` stands for the task's instruction. A child with no prompt runs the parent's remaining prompts, so `finish` gets the instruction:

```bash
bench branch --tasks-dir tasks/fruit-list --agent claude-agent-acp -m deepseek/deepseek-flash \
  --secrets-file ~/.config/benchflow/deepseek.env \
  --prompt "Create /app/fruit.txt with one line: apple" --prompt @instruction \
  --checkpoint-after-prompt 1 \
  --child label=finish \
  --child "label=stop-early,prompt=Add one line to /app/fruit.txt: banana. Do nothing else." \
  --retain-snapshots --jobs-dir jobs/branch-in-run
```

```text
[1/1] fruit-list: claude-agent-acp on docker, 2 children after prompt 1
...
Prompt 1/1: Create /app/fruit.txt with one line: apple...
  → end_turn, 1 total tool calls
Process terminated
Snapshot created: bf-snap-fruit-list-0550d37ff034 (sha256:f1f86377...); 0 credential file(s) kept out of it
...
│ fruit-list │ finish     │ checkpoint │ scored │ 1      │ verifier │
│ fruit-list │ stop-early │ checkpoint │ scored │ 0      │ verifier │
...
fruit-list: V = 0.5, fork completed, parent restored, parent reward 1, kept snapshot bf-snap-fruit-list-0550d37ff034
```

After the children, the parent's sandbox was put back to the checkpoint, the parent ran its second prompt, and it was scored too (`parent reward 1`). `--retain-snapshots` keeps the fork's image, so a later `bench branch --from-checkpoint` on this trial can start from it. Without it, the image is deleted when the command ends.

## 7. Stop a job and resume it

This part uses a script agent, which needs no model. It waits 40 seconds, then writes the answer:

```bash
cat > slow.sh <<'EOF'
#!/bin/bash
sleep 40
printf 'apple\nbanana\ncherry\n' > /app/fruit.txt
EOF
chmod +x slow.sh
bench run tasks/fruit-list -a script:./slow.sh --jobs-dir jobs/stop
```

Stopped with `kill` while the script waited:

```text
...
[fruit-list] Sandbox user agent ready (workspace=/app)
Terminated (SIGTERM): stopped 1 running trial and removed its sandbox.
Partial summary (what finished): ./jobs/stop/2026-12-08__09-32-17/summary.json
Resume with: bench eval resume ./jobs/stop/2026-12-08__09-32-17
```

`bench resume` is `bench eval resume` under a shorter name. It reads the settings the job recorded and runs the trials that have no result:

```bash
bench resume jobs/stop/2026-12-08__09-32-17
```

```text
...
Job: 1 task, 0 done, 1 to run (concurrency=4, warm pool: up to 1 prepared sandbox)
...
[fruit-list] Rewards: {'reward': 1.0}
[PASS] fruit-list (reward=1.00, tools=0)
...
Every attempt: —, tokens unknown (2 attempts, 1 stopped)
Results: jobs/stop/2026-12-08__09-32-17/
```

The stopped trial stays in the job as an attempt of its own. The score counts the finished one.

## 8. Resume starts over

Here the run from step 3 goes into a new jobs folder and is stopped with `kill` during its second prompt, after `prompt:1` was kept:

```bash
bench run tasks/fruit-list -a claude-agent-acp -m deepseek/deepseek-flash \
  --secrets-file ~/.config/benchflow/deepseek.env \
  --prompt "Create /app/fruit.txt with one line: apple" \
  --prompt "Make /app/fruit.txt hold exactly three lines, in this order: apple, banana, cherry." \
  --checkpoints every-prompt --jobs-dir jobs/run-stop
```

```text
...
[fruit-list] Snapshot created: bf-snap-fruit-list-f56a4969b58f (sha256:761cbd59...); 0 credential file(s) kept out of it
[fruit-list] [Step] scene-0-turn-1-agent scene=default role=agent
[fruit-list] Prompt 1/1: Make /app/fruit.txt hold exactly three lines, in this order: apple, banana, cher...
[fruit-list] Process terminated
Terminated (SIGTERM): stopped 1 running trial and removed its sandbox.
Partial summary (what finished): ./jobs/run-stop/2026-12-08__09-34-05/summary.json
Resume with: bench eval resume ./jobs/run-stop/2026-12-08__09-34-05
```

The stopped trial's `checkpoints.json` still lists `prompt:1` as `kept`, and the image is still there. `bench resume` doesn't start, because it can't read the key: it has no `--secrets-file`, and the `BENCHFLOW_SECRETS_FILE` variable doesn't reach it:

```bash
BENCHFLOW_SECRETS_FILE=~/.config/benchflow/deepseek.env bench resume jobs/run-stop/2026-12-08__09-34-05
```

```text
DEEPSEEK_API_KEY required for model 'deepseek/deepseek-flash' but not set. Export it in your shell or put it in a .env file (a key typed into a command stays in your shell history).
```

The same `bench run` command again resumes the job, and has the key:

```text
Resuming into existing job directory: 2026-12-08__09-34-05 (finished tasks are reused; --fresh or another --job-name starts a new job, as a new job_name does in Python)
...
Job: 1 task, 0 done, 1 to run (concurrency=4, warm pool: up to 1 prepared sandbox)
...
[fruit-list] Prompt 1/1: Create /app/fruit.txt with one line: apple...
[fruit-list]   → end_turn, 1 total tool calls
[fruit-list] Snapshot created: bf-snap-fruit-list-36125142bdcc (sha256:65cf90bc...); 0 credential file(s) kept out of it
[fruit-list] [Step] scene-0-turn-1-agent scene=default role=agent
[fruit-list] Prompt 1/1: Make /app/fruit.txt hold exactly three lines, in this order: apple, banana, cher...
[fruit-list]   → end_turn, 2 total tool calls
[fruit-list] Snapshot created: bf-snap-fruit-list-82455d3702f8 (sha256:dc878b76...); 0 credential file(s) kept out of it
...
[fruit-list] Rewards: {'reward': 1.0}
...
Every attempt: ~$0.0084, 90,008 tokens (2 attempts, 1 stopped)
```

The new attempt began again at the first prompt and took new checkpoints. To go on from where the stopped trial was instead, fork from its kept checkpoint:

```bash
bench branch --tasks-dir tasks/fruit-list \
  --from-checkpoint jobs/run-stop/2026-12-08__09-34-05/fruit-list__83463566 --checkpoint prompt:1 \
  --secrets-file ~/.config/benchflow/deepseek.env \
  --child "label=as-asked,prompt=Make /app/fruit.txt hold exactly three lines, in this order: apple, banana, cherry." \
  --child "label=stop-early,prompt=Add one line to /app/fruit.txt: banana. Do nothing else." \
  --jobs-dir jobs/branch-stopped
```

```text
[1/1] fruit-list: claude-agent-acp on docker, 2 children from checkpoint prompt:1 of fruit-list__83463566
...
│ fruit-list │ as-asked   │ checkpoint │ scored │ 1      │ verifier │
│ fruit-list │ stop-early │ checkpoint │ scored │ 0      │ verifier │
...
fruit-list: V = 0.5, fork completed, parent skipped
```

## Flags used here

| Flag | Command | What it does |
|---|---|---|
| `--prompt TEXT` | `bench run`, `bench branch` | A prompt, sent in order; repeat it for more. In `bench branch`, `@instruction` is the task's instruction. |
| `--checkpoints every-prompt` | `bench run` | Keep a snapshot after each prompt, named `prompt:1`, `prompt:2` and so on. `prompt:N[,M]` keeps only those. A trial keeps at most 3 (`"keep": 3` in `checkpoints.json`, set with `--checkpoint-keep`); the oldest is deleted first. |
| `--secrets-file PATH` | `bench run`, `bench branch` | Read provider keys from a `KEY=value` file you own, mode 600, in a folder with mode 700. |
| `--from-checkpoint TRIAL` | `bench branch` | Start the children from a checkpoint the trial kept. `--tasks-dir` must hold the same task. |
| `--checkpoint prompt:N` | `bench branch` | Which kept checkpoint to start from. Without it: the last kept fork, else the last kept checkpoint. |
| `--child "label=NAME,prompt=TEXT"` | `bench branch` | One child; give at least two. Without `prompt=`, the child runs the parent's remaining prompts. |
| `--checkpoint-after-prompt N` | `bench branch` | Without `--from-checkpoint`: fork after the parent's first N prompts. |
| `--retain-snapshots` | `bench branch` | Keep the fork's image for a later `--from-checkpoint`. |
| `--jobs-dir PATH` | all three | Where the job folder goes. |
| `PATH` | `bench eval branches` | A job or trial folder. Prints every fork and child with reward, advantage, tokens, cost and sandbox time. |
| `JOB` | `bench resume` | A stopped job's folder. Runs its trials that have no result, with the settings it recorded. |

`bench branch --help` lists the rest.

## What it does not do

- **Only Docker and Daytona in direct mode can snapshot.** `bench branch --sandbox` takes `docker` or `daytona`. Daytona runs a task with a Compose file in Docker in Docker, which can't snapshot: there the branch stops before it runs, saying the sandbox `does not implement container-level snapshot/restore`. Modal can't snapshot either. A run with `--checkpoints` on a sandbox that can't snapshot goes on without checkpoints, logs `Checkpoints requested, but ... cannot snapshot; the run continues without them`, and writes one row with status `unsupported` in `checkpoints.json`.
- **A checkpoint holds the filesystem, nothing else.** The fork in `tree.json` lists what its snapshot leaves out: `agent_session`, `process_memory`, `mounted_contents`, `external_services`, `physical_state`. A process the agent started is not running in the child.
- **Each child starts a new agent conversation.** It doesn't see the parent's messages, so its prompt must make sense on its own, as `finish` and `stop-early` do above. `--resume-session` loads the parent's conversation instead. It needs an agent that keeps its session on disk and can reload it (Claude Code), and a checkpoint taken after a prompt. The oracle has no conversation: its children all run `solve.sh`, and a `prompt=` for one is refused.
- **A fork needs two children or more.** One child is refused with `give at least two top-level --child options`.
- **Only kept checkpoints can be forked.** This run kept `prompt:1` and `prompt:2`:

  ```text
  --checkpoint prompt:3: no such checkpoint in jobs/run/2026-12-08__09-22-24/fruit-list__c47602cb
  ```

- **Checkpoints stay on the machine that made them, until you remove them.** On Docker they are local images. `bench cache list` and `bench cache clean` don't list them. Remove them with Docker:

  ```bash
  docker rmi $(docker images -q "bf-snap-*")
  ```

  A fork from a checkpoint whose image is gone fails once the sandbox has started, with a traceback that ends:

  ```text
  RuntimeError: docker image inspect --format {{json .Config}} bf-snap-fruit-list-5c5757539151 failed: Error response from daemon: No such image: bf-snap-fruit-list-5c5757539151:latest
  ```

- **Resume doesn't use checkpoints,** and `bench resume` can't read a key from `--secrets-file` (step 8). Run the original command again, or export the key, to finish such a job.
- **In 0.10.5, children's rewards come with a warning.** Every child that ran an agent, and the parent after its fork, printed `Reward provenance unverifiable: the agent's processes were still running when test.sh ran`. The run without a fork didn't. In a child's `integrity/verifier-inputs.json`, the one process listed as alive was in state `Z`: it had already exited. The reward is the verifier's; BenchFlow only couldn't prove that nothing else wrote it.
