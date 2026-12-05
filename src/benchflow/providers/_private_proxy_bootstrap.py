"""Own a private proxy and its credentials for as long as its controller lives."""

import contextlib
import json
import os
import runpy
import shutil
import signal
import sys
import threading
from pathlib import Path


def _write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(text)


def _watch_controller(runtime: Path, work: Path) -> None:
    # The launch message was the only data. EOF means even an uncatchable
    # signal took the controller away. Remove the runtime and close the
    # listener immediately so a relay with the old inode exits as well.
    sys.stdin.buffer.read(1)
    shutil.rmtree(runtime, ignore_errors=True)
    shutil.rmtree(work, ignore_errors=True)
    os._exit(1)


def _terminate(_signum, _frame) -> None:
    raise SystemExit(1)


def main() -> None:
    runtime = Path.cwd()
    work = Path(sys.argv[1])
    settings = None
    signal.signal(signal.SIGTERM, _terminate)
    try:
        settings = json.loads(sys.stdin.buffer.readline())
        threading.Thread(
            target=_watch_controller, args=(runtime, work), daemon=True
        ).start()
        _write_private(runtime / "config.yaml", settings["config"])
        if settings["adc"]:
            _write_private(
                runtime / "application_default_credentials.json", settings["adc"]
            )

        # Python provider libraries read os.getenv. Execs inherit the original
        # native environment, which never contained these credentials.
        os.environ = settings["env"]  # noqa: B003
        sys.path.insert(0, str(work))
        sys.argv = ["litellm", *settings["args"]]

        if settings["unix_socket"]:
            import uvicorn

            run = uvicorn.run

            def run_on_socket(*args, **kwargs):
                # Relative to the private cwd, even when its absolute path
                # exceeds Linux's Unix socket address limit.
                return run(*args, **kwargs, uds="proxy.sock")

            uvicorn.run = run_on_socket  # ty: ignore[invalid-assignment]

        runpy.run_path(str(work / "sitecustomize.py"), run_name="sitecustomize")
        from litellm.proxy.proxy_cli import run_server

        run_server()
    finally:
        if settings is None:
            # A controller that died before delivering a complete message
            # never reached the stage where it could collect its logs.
            shutil.rmtree(runtime, ignore_errors=True)
            shutil.rmtree(work, ignore_errors=True)
        else:
            # Normal stop leaves the logs for the controller to collect.
            for name in (
                "config.yaml",
                "application_default_credentials.json",
                "proxy.sock",
            ):
                with contextlib.suppress(OSError):
                    (runtime / name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
