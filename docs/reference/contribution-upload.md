# Contribution upload

`bench hub push <job> --to terminal-bench@2.0` submits a finished job for
scanning and digest matching. The target accepts `name@version` and
`owner/name@version`, using the same dataset pin as `bench run -d`. If the job
recorded a dataset, the target must match it. Use `--dry-run` with `--to` to
check the recorded trial digests and see the agent and model summary offline.

## Request

`POST /api/v1/contributions` uses the Hub API key as a bearer token and sends
two multipart form parts.

- `file` is the gzip-compressed job archive used by workspace push, leaving out
  `integrity/links-*.json` link inventories (such as
  `integrity/links-before-turn.json`).
- `manifest` is a text form field containing a JSON object.

```json
{
  "dataset": "owner/name@version",
  "benchflow_build": {
    "version": "0.10.4",
    "commit": null,
    "dirty": false
  },
  "counts": {"trials": 1, "digests_present": 1},
  "trials": [
    {
      "folder": "sample__abc123",
      "task_digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "reward": 0.75,
      "outcome": "completed",
      "agent": {"name": "codex-acp", "version": "0.9.2"},
      "model": "provider/model",
      "settings": {
        "harness": "acp",
        "effort": "high",
        "sandbox": "docker",
        "network_mode": "no-network",
        "skip_install": false,
        "timeout_sec": 180,
        "budget": {"max_cost_usd": 5},
        "trial_budget": {"tokens": 900, "turns": 8}
      },
      "omitted_records": [
        {
          "path": "integrity/links-before-turn.json",
          "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
          "size": 1234
        }
      ]
    }
  ]
}
```

The folder is relative to the job folder inside the archive. The manifest and
`scoring.json` count the attempts the SDK kept, using the archive's raw-evidence
exclusions. Each trial's `omitted_records` lists any `integrity/links-*.json`
files left out of the contribution archive, with each file's path relative to
the trial folder, SHA-256 hex digest, and byte size. Each digest comes from that
trial's recorded metadata. `reward` is the SDK's extracted reward and `outcome`
is the recorded agent outcome status.
The effective network mode comes from the trial's record or a run card with
a single mode. Unknown values are `null`. BenchFlow build details come from the
run's records. The Hub gets the submitter's identity from the key owner.

The manifest uses the archive's credential masking before preview and upload.
A target or trial folder whose name would change under masking causes the
command to refuse the contribution, since those names identify the dataset and
archived trial.

## Response

On success the Hub returns a JSON object with a contribution `id` and
`state: "quarantined"`. The contribution is pending scanning and digest
matching. An HTTP 404 produces a message to use a Hub with contribution
uploads enabled. Use the workspace push options `--dataset` and `--label`
without `--to`.
