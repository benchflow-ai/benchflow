---
name: bff-experiment-review
description: Audit existing BenchFlow Fast rollout trajectories and experiment artifacts for health, isolation, provenance, and training-data readiness. Use only when the user explicitly asks to review trajectories, failed or timed-out runs, skill leakage, verifier isolation, reward hacking, or experiment publishability. Do not use for ordinary code review or release preparation.
---

# BFF Experiment Review

Review existing artifacts first. Do not rerun an experiment merely because an
artifact is incomplete; report the gap and rerun only when asked.

## Two separate verdicts

Do not conflate a valid benchmark rollout with publishable training data.

### Operational rollout health

A rollout is operationally healthy when:

- `result.json` is parseable and identifies task, Agent, model, runtime, timing,
  reward, and terminal status;
- `trajectory/acp_trajectory.jsonl` is complete enough to reconstruct the Agent
  attempt;
- the Agent received the intended prompt and workspace;
- verifier/oracle/credentials/task skills remained isolated by phase;
- the verifier scored the same workspace after Agent completion or timeout;
- failures are classified as Agent capability, contract/configuration, runtime,
  provider, or verifier failures.

An incorrect answer may be a healthy `fail`. A provider, credential, mount,
runtime, or verifier failure is not an Agent failure.

### Training-data readiness

Training data additionally requires recoverable provider request/response data,
token usage, and a valid `results.jsonl` row with `training_ready=true`.

Some native ACP Agents expose only the ACP trajectory and
`agent_native_acp` usage. Such a rollout may be operationally healthy, but it
must be marked `training_ready=false` with a reason and excluded from published
training data. Missing `llm_trajectory.jsonl` is therefore not automatically a
benchmark-release blocker.

## Fast triage

Inspect each rollout in this order and stop expanding artifacts once the cause
is established:

1. Read `result.json` for terminal status, reward, error categories, skill mode,
   tool counts, token usage, and phase timing.
2. Read `verifier/test-stdout.txt` and `verifier/ctrf.json` for the concrete
   scoring cause. Do not infer the cause from reward alone.
3. Open `trajectory.html` when present, then use
   `trajectory/acp_trajectory.jsonl` to reconstruct the human-readable attempt.
4. Inspect `trajectory/llm_trajectory.jsonl` only when exact system prompts,
   tool arguments, provider responses, or usage provenance are needed.
5. Read `results.jsonl` for `training_ready`, truncation, stop condition, and the
   standardized training row.
6. Inspect `artifacts/workspace/` only when the verifier and trajectory disagree
   or the final artifact itself is material to the diagnosis.

Build a compact comparison table early with task, Agent, model, runtime, skill
mode, reward, passed/failed verifier cases, tool calls, skill invocations,
tokens, and phase timing. Prefer targeted `jq` and `rg` queries over dumping
large JSONL records. Prefer the normalized trajectory under `trajectory/`; use
`agent/acp_trajectory.jsonl` only to investigate export discrepancies.

## Review procedure

1. Enumerate the requested matrix by task, Agent, model, skill mode, trial, and
   runtime. Mark missing, duplicate, stale, and current slots.
2. Inspect raw configuration, result, trajectory, verifier, and training-row
   artifacts. Do not accept aggregate counts as sole evidence.
3. Check no-skill runs for task-skill leakage and with-skill runs for expected
   injection evidence.
4. Check paths, mounts, workspace hashes, runtime image/digest, setup hash,
   credential isolation, and verifier timing.
5. Investigate suspicious scores or hidden-file access as possible reward
   hacking.
6. Report separate operational-health and training-readiness verdicts.

## Interpretation traps

- Distinguish parameterized pytest cases in `test-stdout.txt` from logical test
  functions aggregated in `ctrf.json`; report both when their counts differ.
- Prove skill injection or leakage from the Agent's system prompt and actual
  skill calls. Directory names and requested configuration are not sufficient.
- Compare task digest, initial workspace hash, template/data hashes, Agent
  version, model, and runtime before attributing a difference to skill mode.
- Decompose total time into environment setup, Agent setup, Agent execution, and
  verifier time. Do not attribute setup or verifier variance to the Agent or
  skill without supporting trajectory evidence.
- Check that Agent self-validation covers the same document, file, or state
  surfaces as its implementation. Shared blind spots can produce false success
  claims.
- For DOCX tasks, raw XML regex searches may miss placeholders split across Word
  runs. Prefer recursive document-aware verifier evidence.
- Treat mutable runtime image tags, missing image digests, null setup hashes, or
  absent environment manifests as reproducibility warnings; do not
  automatically classify them as Agent failures.
- Treat a single paired trial as mechanistic evidence, not an estimate of the
  general success-rate effect. Inspect case-level failures when reward is binary.

## Report

Return, in order:

- blockers;
- matrix coverage and quarantined slots;
- artifact evidence with exact paths;
- operational verdict: healthy, healthy with quarantines, or unhealthy;
- training-data verdict: publishable, partially publishable, or not publishable;
- the smallest requested next action.

Do not commit, publish, delete artifacts, run tests, or launch replacement
experiments unless explicitly requested.
