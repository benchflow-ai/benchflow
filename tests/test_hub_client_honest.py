"""Against a Hub that can't do what was asked, `bench` says what the Hub is, and `bench hub push` says a push
worked only when the Hub linked the run to its dataset and kept its trial folders.

A Hub from before the dataset registry knows no registry route: a GET answers 404 "Not Found" and a POST
405, from its page route, and its route list (``/api/openapi.json``) names no ``/api/v1/registry``. Its upload
route takes no dataset and drops the job folder after reading the traces. So "check the name and version" or
"check the Hub address and your key" sent people the wrong way, and a push to it printed a green tick for a run
no version will ever count. ``FakeHub(registry=False)`` answers that way; ``FakeHub()`` answers as registry v1
does, with switches for the answers a push must not take as success.

Guards the fix for the misleading next steps and false pushes of the first Hub client.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
import threading
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

from benchflow._utils.dataset_registry import DatasetResolutionError, resolve_dataset
from benchflow.cli.main import app

NO_REGISTRY = "has no dataset registry"


def _fields(content_type: str, raw: bytes) -> dict[str, str]:
    msg = BytesParser(policy=HTTP).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode() + raw
    )
    return {
        part.get_param("name", header="content-disposition"): part.get_content()
        for part in msg.iter_parts()
        if not part.get_filename()
    }


class FakeHub:
    """A Hub on 127.0.0.1. ``registry=False`` answers as a Hub did before it had the dataset registry; the other
    switches make a registry Hub's answers go wrong one way each."""

    def __init__(
        self,
        *,
        registry: bool = True,
        describe: bool = True,
        link: bool = True,
        keep: bool = True,
        readable: bool = True,
        answer_run: bool = True,
        contributions: bool = False,
    ) -> None:
        self.uploads: list[dict[str, str]] = []
        self.upload_archives: list[bytes] = []
        self.posts: list[str] = []
        self.contributions: list[tuple[dict[str, str], bytes, str | None]] = []
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _send(self, code: int, payload) -> None:
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/api/openapi.json":
                    if not describe:
                        return self._send(404, {"detail": "Not Found"})
                    paths = {
                        "/api/v1/runs/upload": {"post": {}},
                        "/api/v1/runs/{run_id}": {"get": {}},
                    }
                    if registry:
                        paths |= {
                            "/api/v1/registry": {"post": {}},
                            "/api/v1/registry/{org}/{name}/{version}": {"get": {}},
                        }
                    return self._send(200, {"openapi": "3.1.0", "paths": paths})
                if self.path.startswith("/api/v1/registry/"):
                    return self._send(
                        404,
                        {
                            "detail": "no such dataset version"
                            if registry
                            else "Not Found"
                        },
                    )
                m = re.fullmatch(r"/api/v1/runs/([\w-]+)", self.path)
                if m:
                    if not readable:
                        return self._send(403, {"detail": "needs the 'read' scope"})
                    kept = registry and keep
                    return self._send(
                        200,
                        {
                            "id": m[1],
                            "job_dir": f"/hub/uploads/{m[1]}/job" if kept else None,
                        },
                    )
                self._send(404, {"detail": "Not Found"})

            def do_POST(self) -> None:
                hub.posts.append(self.path)
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/api/v1/contributions" and contributions:
                    message = BytesParser(policy=HTTP).parsebytes(
                        f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
                        + raw
                    )
                    archive = next(
                        part.get_payload(decode=True)
                        for part in message.iter_parts()
                        if part.get_param("name", header="content-disposition")
                        == "file"
                        and part.get_filename()
                    )
                    hub.contributions.append(
                        (
                            _fields(self.headers["Content-Type"], raw),
                            archive,
                            self.headers.get("Authorization"),
                        )
                    )
                    return self._send(202, {"id": "contrib_1", "state": "quarantined"})
                if self.path == "/api/v1/registry" and not registry:
                    return self._send(405, {"detail": "Method Not Allowed"})
                if self.path == "/api/v1/runs/upload":
                    message = BytesParser(policy=HTTP).parsebytes(
                        f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
                        + raw
                    )
                    archive = next(
                        part.get_payload(decode=True)
                        for part in message.iter_parts()
                        if part.get_param("name", header="content-disposition")
                        == "file"
                        and part.get_filename()
                    )
                    fields = _fields(self.headers["Content-Type"], raw)
                    hub.uploads.append(fields)
                    hub.upload_archives.append(archive)
                    if not answer_run:
                        return self._send(200, {"imported": []})
                    run = {"run_id": "run_1", "n_traces": 1}
                    if registry and link and fields.get("dataset"):
                        run |= {
                            "dataset": fields["dataset"],
                            "dataset_content": "checked",
                        }
                    return self._send(200, {"imported": [run]})
                self._send(404, {"detail": "Not Found"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def make_hub(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BENCHFLOW_HUB_URL", raising=False)
    monkeypatch.delenv("BENCHFLOW_HUB_TOKEN", raising=False)
    made: list[FakeHub] = []

    def make(**kw) -> FakeHub:
        made.append(FakeHub(**kw))
        return made[-1]

    yield make
    for hub in made:
        hub.server.shutdown()


def _job(root: Path, dataset: str | None = "acme/tasks@1") -> Path:
    """A finished run's folder, its trial recording the dataset it ran when ``dataset`` is set."""
    job = root / "jobs" / "2026-11-07__00-00-00"
    trial = job / "hello__abc"
    (trial / "verifier").mkdir(parents=True)
    (job / "summary.json").write_text("{}")
    name, _, version = (dataset or "").partition("@")
    record = {"dataset_name": name, "dataset_version": version} if dataset else {}
    (trial / "config.json").write_text(json.dumps(record))
    (trial / "verifier" / "reward.txt").write_text("1")
    return job


def _out(result) -> str:
    return " ".join(result.output.split())


def test_show_on_a_hub_without_the_registry_says_so(make_hub) -> None:
    hub = make_hub(registry=False)
    result = CliRunner().invoke(app, ["hub", "show", "acme/tasks@1", "--hub", hub.url])
    out = _out(result)
    assert result.exit_code == 2, out
    assert NO_REGISTRY in out
    assert "check the name and version" not in out
    assert "bench run <tasks-dir>" in out


def test_publish_to_a_hub_without_the_registry_says_so(tmp_path, make_hub) -> None:
    hub = make_hub(registry=False)
    task = tmp_path / "src" / "hello"
    task.mkdir(parents=True)
    (task / "task.md").write_text("---\ntask:\n  name: hello\n---\n\nSay hello.\n")
    result = CliRunner().invoke(
        app,
        [
            "hub",
            "publish",
            str(tmp_path / "src"),
            "--name",
            "acme/tasks@1",
            "--hub",
            hub.url,
        ],
    )
    out = _out(result)
    assert result.exit_code == 2, out
    assert NO_REGISTRY in out
    assert "check the Hub address and your key" not in out


def test_running_by_name_from_a_hub_without_the_registry_says_so(make_hub) -> None:
    hub = make_hub(registry=False)
    with pytest.raises(DatasetResolutionError) as failed:
        resolve_dataset("acme/tasks@1", registry=f"hub:{hub.url}")
    assert NO_REGISTRY in str(failed.value)
    assert "shows what the Hub holds" not in failed.value.hint
    assert "bench run <tasks-dir>" in failed.value.hint
    assert failed.value.exit_code == 2


def test_a_missing_version_on_a_registry_hub_still_asks_for_the_name(make_hub) -> None:
    hub = make_hub()
    result = CliRunner().invoke(app, ["hub", "show", "acme/tasks@9", "--hub", hub.url])
    out = _out(result)
    assert result.exit_code == 2, out
    assert "check the name and version" in out
    assert NO_REGISTRY not in out


def test_a_hub_without_a_route_list_gets_both_possibilities(make_hub) -> None:
    hub = make_hub(describe=False)
    result = CliRunner().invoke(app, ["hub", "show", "acme/tasks@1", "--hub", hub.url])
    out = _out(result)
    assert result.exit_code == 2, out
    assert "check the name and version" in out
    assert "without the dataset registry" in out


def test_push_refuses_a_dataset_the_hub_cannot_link(tmp_path, make_hub) -> None:
    hub = make_hub(registry=False)
    result = CliRunner().invoke(
        app, ["hub", "push", str(_job(tmp_path)), "--hub", hub.url]
    )
    out = _out(result)
    assert result.exit_code == 2, out
    assert NO_REGISTRY in out and "nothing was uploaded" in out
    assert hub.uploads == []
    assert "✓" not in out


def test_push_fails_when_the_hub_keeps_no_trial_folders(tmp_path, make_hub) -> None:
    hub = make_hub(registry=False)
    result = CliRunner().invoke(
        app, ["hub", "push", str(_job(tmp_path, dataset=None)), "--hub", hub.url]
    )
    out = _out(result)
    assert result.exit_code == 1, out
    assert "kept no trial folders" in out and "run_1" in out
    assert "✓" not in out


def test_push_fails_when_the_hub_drops_the_link(tmp_path, make_hub) -> None:
    hub = make_hub(link=False)
    result = CliRunner().invoke(
        app, ["hub", "push", str(_job(tmp_path)), "--hub", hub.url]
    )
    out = _out(result)
    assert result.exit_code == 1, out
    assert "isn't linked to acme/tasks@1" in out
    assert "✓" not in out


def test_push_fails_when_a_registry_hub_drops_the_folders(tmp_path, make_hub) -> None:
    hub = make_hub(keep=False)
    result = CliRunner().invoke(
        app, ["hub", "push", str(_job(tmp_path)), "--hub", hub.url]
    )
    out = _out(result)
    assert result.exit_code == 1, out
    assert "kept no trial folders" in out
    assert "✓" not in out


def test_push_fails_when_the_key_cannot_read_the_run_back(tmp_path, make_hub) -> None:
    hub = make_hub(readable=False)
    result = CliRunner().invoke(
        app, ["hub", "push", str(_job(tmp_path)), "--hub", hub.url]
    )
    out = _out(result)
    assert result.exit_code == 1, out
    assert "read scope" in out
    assert "✓" not in out


def test_push_fails_when_the_hub_answers_without_a_run(tmp_path, make_hub) -> None:
    hub = make_hub(answer_run=False)
    result = CliRunner().invoke(
        app, ["hub", "push", str(_job(tmp_path)), "--hub", hub.url]
    )
    out = _out(result)
    assert result.exit_code == 1, out
    assert "without a run" in out
    assert "✓" not in out


def test_push_succeeds_when_linked_and_kept(tmp_path, make_hub) -> None:
    hub = make_hub()
    result = CliRunner().invoke(
        app, ["hub", "push", str(_job(tmp_path)), "--hub", hub.url]
    )
    out = _out(result)
    assert result.exit_code == 0, out
    assert "✓ Pushed" in out and "linked to acme/tasks@1" in out
    assert hub.uploads[-1]["dataset"] == "acme/tasks@1"
    assert hub.posts == ["/api/v1/runs/upload"]


def _named_job(root: Path, layout: str) -> Path:
    """A finished job named demo2 as bench run writes it: the job folder
    holding its own summary.json (``flat``), or one run below it (``run``)."""
    job = root / "jobs" / "demo2"
    run = job if layout == "flat" else job / "2026-11-18__01-00-00"
    trial = run / "hello__abc"
    (trial / "verifier").mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({"job_name": "demo2"}))
    (job / "summary.json").write_text(json.dumps({"job_name": "demo2"}))
    (trial / "config.json").write_text("{}")
    (trial / "verifier" / "reward.txt").write_text("1")
    return job


@pytest.mark.parametrize("layout", ["flat", "run"])
def test_push_names_the_run_after_its_job(tmp_path, make_hub, layout) -> None:
    """`bench hub push jobs/demo2` showed the run as "jobs" (the
    jobs folder) and sent no name, so the Hub named it after the archive's
    folder. Its name is the job's, printed and sent."""
    hub = make_hub()
    result = CliRunner().invoke(
        app, ["hub", "push", str(_named_job(tmp_path, layout)), "--hub", hub.url]
    )
    out = _out(result)
    assert result.exit_code == 0, out
    assert "Pushing demo2:" in out, out
    assert "Pushed demo2 to the Hub" in out
    assert "Pushed jobs" not in out
    assert hub.uploads[-1]["name"] == "demo2"
    # Kept and stored, with no dataset recorded: the tick, then the line
    # saying what it doesn't count for.
    assert "not linked: the job recorded no dataset" in out


def test_push_label_names_the_run(tmp_path, make_hub) -> None:
    hub = make_hub()
    CliRunner().invoke(
        app,
        [
            "hub",
            "push",
            str(_named_job(tmp_path, "flat")),
            *("--hub", hub.url, "--label", "baseline-a"),
        ],
    )
    assert hub.uploads[-1]["name"] == "baseline-a"


def test_push_says_what_arrived_and_what_did_not_a_line_each(
    tmp_path, make_hub
) -> None:
    """The stored run, then each thing the Hub
    does not have, on lines of their own, the missing dataset among them;
    still no tick and exit 1."""
    hub = make_hub(registry=False)
    result = CliRunner().invoke(
        app, ["hub", "push", str(_named_job(tmp_path, "flat")), "--hub", hub.url]
    )
    lines = [line.strip() for line in result.output.splitlines() if line.strip()]
    assert result.exit_code == 1, result.output
    first = next(
        i for i, line in enumerate(lines) if "stored demo2 as run run_1" in line
    )
    assert lines[first].endswith("but not all of it:"), lines[first]
    assert lines[first + 1].startswith("not kept: the Hub kept no trial folders")
    assert lines[first + 2].startswith("not linked: the job recorded no dataset")
    assert "--dataset org/name@version" in result.output
    assert "✓" not in result.output


TARGET = "acme/tasks@1"
DIGEST = "sha256:" + "a" * 64


@pytest.fixture
def contribution_job(tmp_path):
    job = _job(tmp_path)
    trial = job / "hello__abc"
    (trial / "config.json").write_text(
        json.dumps(
            {
                "agent": "codex-acp",
                "harness_versions": {"adapter": {"version": "0.9.2"}},
                "model": "fixture/model",
                "environment": "docker",
                "harness_mode": "acp",
                "skip_install": False,
                "timeout_sec": 180,
                "task_digest": DIGEST,
                "agent_env": {"OPERATOR_SETTING": "config-only-value"},
            }
        )
    )
    (trial / "result.json").write_text(
        json.dumps(
            {
                "task_name": "hello",
                "task_digest": DIGEST,
                "rewards": {"reward": 0.75},
                "agent_outcome": {
                    "status": "completed",
                    "detail": "private-outcome-text",
                },
                "trial_budget": {"budget": {"tokens": 900, "turns": 8}},
            }
        )
    )
    (job / "run-card.json").write_text(
        json.dumps(
            {
                "build_host": "local-machine",
                "benchflow_build": {
                    "version": "0.10.4",
                    "commit": "b" * 40,
                    "dirty": False,
                },
                "model": {"id": "fixture/model", "effort": "high"},
                "budget": {"max_cost_usd": 5, "private": "not-a-budget"},
                "network": {"no-network": 1},
                "settings": [{"name": "OPERATOR_SETTING", "value": "card-only-value"}],
            }
        )
    )
    return job


def test_push_contribution_sends_manifest_and_job_archive(
    contribution_job, make_hub, monkeypatch
):
    """Guard the contribution upload introduced by this PR."""
    hub = make_hub(contributions=True, registry=False)
    monkeypatch.setenv("BENCHFLOW_HUB_TOKEN", "test-upload-key")
    monkeypatch.setenv("OPERATOR_SETTING", "host-only-value")
    result = CliRunner().invoke(
        app, ["hub", "push", str(contribution_job), "--to", TARGET, "--hub", hub.url]
    )
    assert result.exit_code == 0, result.output
    assert "contrib_1" in result.output and "quarantined" in result.output
    assert hub.posts == ["/api/v1/contributions"]
    fields, archive, auth = hub.contributions[0]
    assert auth == "Bearer test-upload-key"
    assert set(fields) == {"manifest"}
    assert json.loads(fields["manifest"]) == {
        "dataset": TARGET,
        "benchflow_build": {"version": "0.10.4", "commit": "b" * 40, "dirty": False},
        "counts": {"trials": 1, "digests_present": 1},
        "trials": [
            {
                "folder": "hello__abc",
                "task_digest": DIGEST,
                "reward": 0.75,
                "outcome": "completed",
                "agent": {"name": "codex-acp", "version": "0.9.2"},
                "model": "fixture/model",
                "settings": {
                    "harness": "acp",
                    "effort": "high",
                    "sandbox": "docker",
                    "network_mode": "no-network",
                    "skip_install": False,
                    "timeout_sec": 180,
                    "budget": {"max_cost_usd": 5},
                    "trial_budget": {"tokens": 900, "turns": 8},
                },
                "omitted_records": [],
            }
        ],
    }
    from benchflow.cli._hub_client import _pack_job

    comparison = contribution_job.parent / "workspace-upload.tar.gz"
    _pack_job(contribution_job, comparison)
    with (
        tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as uploaded,
        tarfile.open(comparison) as workspace,
    ):
        assert uploaded.getnames() == workspace.getnames()
        for member in uploaded:
            if member.isfile():
                assert (
                    uploaded.extractfile(member).read()
                    == workspace.extractfile(member.name).read()
                )


def test_push_contribution_reports_all_missing_digests(contribution_job, make_hub):
    hub = make_hub(contributions=True)
    for name in ("lost-a__xyz", "lost-b__xyz"):
        trial = contribution_job / name
        trial.mkdir()
        (trial / "result.json").write_text("{}")
    result = CliRunner().invoke(
        app, ["hub", "push", str(contribution_job), "--to", TARGET, "--hub", hub.url]
    )
    assert result.exit_code == 2
    out = _out(result)
    assert "task_digest" in out and "lost-a__xyz" in out and "lost-b__xyz" in out
    assert hub.posts == []


def test_push_contribution_dry_run_needs_no_hub_or_archive(
    contribution_job, make_hub, monkeypatch
):
    from benchflow.cli import _hub_client

    def unexpected_pack(*args, **kwargs):
        pytest.fail("dry run tried to pack the job")

    monkeypatch.setattr(_hub_client, "_pack_job", unexpected_pack)
    result = CliRunner().invoke(
        app, ["hub", "push", str(contribution_job), "--to", TARGET, "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    out = _out(result)
    assert "1 trial" in out and "1/1 digests present" in out
    assert "codex-acp" in out and "fixture/model" in out


def test_push_contribution_old_hub_does_not_fall_back(contribution_job, make_hub):
    hub = make_hub()
    result = CliRunner().invoke(
        app, ["hub", "push", str(contribution_job), "--to", TARGET, "--hub", hub.url]
    )
    assert result.exit_code == 1
    assert "does not support contributions" in _out(result)
    assert hub.posts == ["/api/v1/contributions"]


def _update_record(path, **fields):
    path.write_text(json.dumps(json.loads(path.read_text()) | fields))


def test_push_contribution_masks_manifest_and_preview(contribution_job, make_hub):
    """Guard credential masking in both paths of PR #421."""
    hub = make_hub(contributions=True)
    secret = "fixture-token-for-credential-masking"
    config = contribution_job / "hello__abc" / "config.json"
    _update_record(config, model=f"Bearer {secret}")
    _update_record(config.with_name("result.json"), model=f"Bearer {secret}")
    args = ["hub", "push", str(contribution_job), "--to", TARGET, "--hub", hub.url]

    preview = CliRunner().invoke(app, [*args, "--dry-run"])
    assert preview.exit_code == 0, preview.output
    assert secret not in preview.output
    assert hub.posts == []

    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    fields, archive, _ = hub.contributions[0]
    with tarfile.open(fileobj=io.BytesIO(archive)) as packed:
        archived = json.load(
            packed.extractfile(f"{contribution_job.name}/hello__abc/config.json")
        )
        scoring = packed.extractfile(f"{contribution_job.name}/scoring.json").read()
    assert secret.encode() not in scoring
    model = json.loads(fields["manifest"])["trials"][0]["model"]
    assert secret not in fields["manifest"]
    assert model == archived["model"]
    assert model in preview.output


def test_push_contribution_excludes_raw_evidence_from_both_parts(
    contribution_job, make_hub
):
    """Guard the shared archive and manifest exclusions in PR #421."""
    hub = make_hub(contributions=True)
    for name in ("hosted_env/vf-results", "vf-results", ".venv", ".env"):
        raw = contribution_job / name / "private-trial"
        raw.mkdir(parents=True)
        (raw / "result.json").write_text(
            json.dumps(
                {
                    "task_name": "private-task",
                    "rollout_name": "private-trial",
                    "task_digest": DIGEST,
                    "agent_outcome": {"status": "private-outcome"},
                }
            )
        )

    result = CliRunner().invoke(
        app, ["hub", "push", str(contribution_job), "--to", TARGET, "--hub", hub.url]
    )
    assert result.exit_code == 0, result.output
    fields, archive, _ = hub.contributions[0]
    manifest = json.loads(fields["manifest"])
    assert [entry["folder"] for entry in manifest["trials"]] == ["hello__abc"]
    assert "private-outcome" not in fields["manifest"]
    with tarfile.open(fileobj=io.BytesIO(archive)) as packed:
        results = {name for name in packed.getnames() if name.endswith("/result.json")}
        assert results == {f"{contribution_job.name}/hello__abc/result.json"}
        scoring = json.load(packed.extractfile(f"{contribution_job.name}/scoring.json"))
        assert [entry["task"] for entry in scoring["trials"]] == ["hello"]


def test_push_contribution_uses_scoring_kept_attempts(contribution_job, make_hub):
    """Guard retry and resume selection in PR #421."""
    from benchflow._utils.attempt_decision import FINAL, RETRIED, record_decision

    hub = make_hub(contributions=True)
    for suffix, decision, attempt in (("old", FINAL, 1), ("retry", RETRIED, 2)):
        path = contribution_job / f"hello__{suffix}"
        path.mkdir()
        (path / "result.json").write_text(
            json.dumps({"task_name": "hello", "rollout_name": path.name})
        )
        record_decision(path, decision, task="hello", attempt=attempt)
    kept = contribution_job / "hello__abc"
    record_decision(kept, FINAL, task="hello", attempt=3)
    _update_record(kept / "result.json", rollout_name=kept.name)

    result = CliRunner().invoke(
        app, ["hub", "push", str(contribution_job), "--to", TARGET, "--hub", hub.url]
    )
    assert result.exit_code == 0, result.output
    fields, archive, _ = hub.contributions[0]
    manifest = json.loads(fields["manifest"])
    assert manifest["counts"] == {"trials": 1, "digests_present": 1}
    with tarfile.open(fileobj=io.BytesIO(archive)) as packed:
        scoring = json.load(packed.extractfile(f"{contribution_job.name}/scoring.json"))
    assert (
        [entry["folder"] for entry in manifest["trials"]]
        == [entry["trial"] for entry in scoring["trials"]]
        == [kept.name]
    )


@pytest.mark.parametrize(
    ("card_modes", "trial_mode", "expected"),
    [
        ({"no-network": 1}, None, "no-network"),
        ({"public": 1, "no-network": 1}, None, None),
        ({"public": 1, "no-network": 1}, "allowlist", "allowlist"),
    ],
)
def test_push_contribution_reports_effective_network(
    contribution_job, make_hub, card_modes, trial_mode, expected
):
    """Guard the recorded effective network mode in PR #421."""
    hub = make_hub(contributions=True)
    config = contribution_job / "hello__abc" / "config.json"
    _update_record(
        config,
        network_mode=trial_mode,
        config_override={"patch": {"sandbox": {"network_mode": "public"}}},
    )
    _update_record(contribution_job / "run-card.json", network=card_modes)
    result = CliRunner().invoke(
        app, ["hub", "push", str(contribution_job), "--to", TARGET, "--hub", hub.url]
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads(hub.contributions[0][0]["manifest"])
    assert manifest["trials"][0]["settings"]["network_mode"] == expected


def test_push_contribution_accepts_registry_dataset_name(contribution_job, make_hub):
    """Guard unscoped registry pins in PR #421."""
    hub = make_hub(contributions=True)
    _update_record(
        contribution_job / "summary.json",
        dataset_name="terminal-bench",
        dataset_version="2.0",
    )
    result = CliRunner().invoke(
        app,
        [
            "hub",
            "push",
            str(contribution_job),
            "--to",
            "terminal-bench@2.0",
            "--hub",
            hub.url,
        ],
    )
    assert result.exit_code == 0, result.output
    assert (
        json.loads(hub.contributions[0][0]["manifest"])["dataset"]
        == "terminal-bench@2.0"
    )


@pytest.mark.parametrize(
    "record",
    [
        "summary.json",
        "evaluation.json",
        "hello__abc/config.json",
        "hello__abc/result.json",
    ],
)
def test_push_contribution_refuses_different_recorded_dataset(
    contribution_job, make_hub, record
):
    """Guard dataset mismatch refusal in PR #421."""
    hub = make_hub(contributions=True)
    path = contribution_job / record
    if not path.exists():
        path.write_text("{}")
    _update_record(path, dataset_name="terminal-bench", dataset_version="2.0")
    args = ["hub", "push", str(contribution_job), "--to", TARGET, "--hub", hub.url]
    for flags in (["--dry-run"], []):
        result = CliRunner().invoke(app, [*args, *flags])
        assert result.exit_code == 2, result.output
        assert "terminal-bench@2.0" in result.output and TARGET in result.output
        assert hub.posts == []


def test_push_contribution_omits_link_inventories_and_records_digests(
    contribution_job, make_hub
):
    """Guard the link-inventory omission for contribution pushes in PR #421."""
    hub = make_hub(contributions=True)
    integrity = contribution_job / "hello__abc" / "integrity"
    integrity.mkdir(parents=True)
    before_bytes = json.dumps(
        {
            "engine": "bfx",
            "links": {
                "/usr/lib/x86_64-linux-gnu/libcrypto.so": "libcrypto.so.3",
                "/lib/x86_64-linux-gnu/libssl.so": "libssl.so.3",
            },
            "ids": {},
            "roots": ["/"],
            "complete": True,
            "why": None,
        }
    ).encode("utf-8")
    after_bytes = json.dumps(
        {
            "engine": "bfx",
            "links": {"/usr/lib/x86_64-linux-gnu/libz.so": "libz.so.1.3"},
            "ids": {},
            "roots": ["/"],
            "complete": True,
            "why": None,
        }
    ).encode("utf-8")
    verdict_bytes = json.dumps({"verdict": "clean"}).encode("utf-8")
    (integrity / "links-before-turn.json").write_bytes(before_bytes)
    (integrity / "links-after-grading.json").write_bytes(after_bytes)
    (integrity / "claim_verdict.json").write_bytes(verdict_bytes)

    contrib = CliRunner().invoke(
        app, ["hub", "push", str(contribution_job), "--to", TARGET, "--hub", hub.url]
    )
    assert contrib.exit_code == 0, contrib.output
    fields, contrib_archive, _ = hub.contributions[0]
    manifest = json.loads(fields["manifest"])
    assert manifest["trials"][0]["omitted_records"] == [
        {
            "path": "integrity/links-after-grading.json",
            "sha256": hashlib.sha256(after_bytes).hexdigest(),
            "size": len(after_bytes),
        },
        {
            "path": "integrity/links-before-turn.json",
            "sha256": hashlib.sha256(before_bytes).hexdigest(),
            "size": len(before_bytes),
        },
    ]
    prefix = f"{contribution_job.name}/hello__abc/integrity"
    with tarfile.open(fileobj=io.BytesIO(contrib_archive)) as packed:
        names = set(packed.getnames())
    assert f"{prefix}/links-before-turn.json" not in names
    assert f"{prefix}/links-after-grading.json" not in names
    assert f"{prefix}/claim_verdict.json" in names

    workspace = CliRunner().invoke(
        app,
        ["hub", "push", str(contribution_job), "--dataset", TARGET, "--hub", hub.url],
    )
    assert workspace.exit_code == 0, workspace.output
    with tarfile.open(fileobj=io.BytesIO(hub.upload_archives[-1])) as packed:
        ws_names = set(packed.getnames())
        assert (
            packed.extractfile(f"{prefix}/links-before-turn.json").read()
            == before_bytes
        )
        assert (
            packed.extractfile(f"{prefix}/links-after-grading.json").read()
            == after_bytes
        )
    assert f"{prefix}/claim_verdict.json" in ws_names


def test_push_contribution_omits_retried_attempt_link_inventories_and_ignores_symlinks(
    contribution_job, make_hub
):
    """Guard retried-attempt omission and symlink filtering in PR #421."""
    from benchflow._utils.attempt_decision import FINAL, RETRIED, record_decision

    hub = make_hub(contributions=True)
    kept = contribution_job / "hello__abc"
    kept_integrity = kept / "integrity"
    kept_integrity.mkdir(parents=True)
    (kept_integrity / "claim_verdict.json").write_text("{}")
    (kept_integrity / "links-symlink.json").symlink_to(
        kept_integrity / "claim_verdict.json"
    )
    record_decision(kept, FINAL, task="hello", attempt=2)
    _update_record(kept / "result.json", rollout_name=kept.name)

    retried = contribution_job / "hello__retry"
    (retried / "integrity").mkdir(parents=True)
    (retried / "result.json").write_text(
        json.dumps({"task_name": "hello", "rollout_name": retried.name})
    )
    (retried / "integrity" / "links-before-turn.json").write_text(
        json.dumps({"links": {"/usr/lib/libfoo.so": "libfoo.so.1"}})
    )
    record_decision(retried, RETRIED, task="hello", attempt=1)

    result = CliRunner().invoke(
        app, ["hub", "push", str(contribution_job), "--to", TARGET, "--hub", hub.url]
    )
    assert result.exit_code == 0, result.output
    fields, contrib_archive, _ = hub.contributions[0]
    manifest = json.loads(fields["manifest"])
    assert manifest["trials"][0]["omitted_records"] == []
    with tarfile.open(fileobj=io.BytesIO(contrib_archive)) as packed:
        names = set(packed.getnames())
    assert (
        f"{contribution_job.name}/hello__retry/integrity/links-before-turn.json"
        not in names
    )
    assert (
        f"{contribution_job.name}/hello__abc/integrity/links-symlink.json" not in names
    )
