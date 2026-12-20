# BFF Phase 2 acceptance fixtures

These mounted-only tasks exercise setup success, setup failure, setup timeout,
and host-side contract rejection without a task Dockerfile.

```bash
uv run bff eval run \
  --tasks-dir benchmarks/bff-phase2/tasks/setup-success \
  --agent oracle --sandbox docker \
  --runtime-image benchflow-fast-acp:dev \
  --jobs-dir wildskill-eval/jobs

uv run bff eval run \
  --tasks-dir benchmarks/bff-phase2/tasks/setup-timeout \
  --agent oracle --sandbox docker --setup-timeout 1 \
  --runtime-image benchflow-fast-acp:dev \
  --jobs-dir wildskill-eval/jobs
```

`setup-failure` must stop with exit code 23 before Agent launch.
`invalid-contract` must report its missing `sandbox.workdir` and reserved
workspace root before container launch.
