"""Gateway regression seen at c2360364ae with FastAPI and OpenTelemetry 1.46."""

import os
import subprocess
import sys

from benchflow.providers.litellm_runtime import _proxy_process_env


def test_gateway_liveness_with_telemetry_in_parent_env(tmp_path):
    # A separate interpreter makes the provider selection happen at gateway startup.
    env = _proxy_process_env(
        dict(
            os.environ,
            FASTAPI_OTEL_AUTO_CONFIGURE="true",
            OTEL_SDK_DISABLED="false",
        ),
        str(tmp_path),
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
from fastapi.testclient import TestClient
from litellm.proxy.proxy_server import app

assert TestClient(app).get("/health/liveliness").status_code == 200
assert os.environ["FASTAPI_OTEL_AUTO_CONFIGURE"] == "false"
assert os.environ["OTEL_SDK_DISABLED"] == "true"
""",
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        timeout=60,
    )
