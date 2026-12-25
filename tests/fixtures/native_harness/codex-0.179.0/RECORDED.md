# Where these samples come from

All six were recorded on 2026-12-25 on Linux x86_64 (gVisor) with
`record_samples.py --cli codex`, from the CLI published on npm as
`@openai/codex@0.179.0` (binary `codex-linux-x64/vendor/x86_64-unknown-linux-musl/bin/codex`,
sha256 `edfc602904a8b44824d8741ee1c38574ba880734157e17181de72aa56deac316`), run by
Node 22.20.0. Five are the 0.159.3 samples byte for byte; `cancelled` differs only
in its command, which `scripts.json` changed to `timeout 600 sleep 300` after
0.159.3 was recorded.

- `cancelled`: SIGINT comes while the command runs. Codex does not stop on it: the
  command gets no completion event, the turn goes on to its end, and Codex exits 0.
- `deadline`: the server holds the model call one second, then sends what BenchFlow's
  model gate sends a call still open when the trial's time ends (the gate's own
  `_deadline_response`: HTTP 400, `trial_deadline_passed`). Codex exits 1.
- `dropped`: the server closes every connection without an answer. Codex retries five
  times, reporting each as an `error` event, then fails the turn. It exits 1.
