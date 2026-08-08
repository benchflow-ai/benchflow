# syntax=docker/dockerfile:1
# Build from the repository root:
#   docker buildx build --platform linux/arm64,linux/amd64 \
#     -f images/universal-acp/Dockerfile \
#     -t benchflow-fast-acp:dev .

FROM ubuntu:24.04

ARG TARGETARCH

LABEL org.opencontainers.image.title="BenchFlow Fast universal ACP runtime" \
      org.opencontainers.image.description="Pinned Codex, Claude Code, and OpenCode ACP runtime for mounted tasks" \
      org.opencontainers.image.source="https://github.com/zhangle2088/benchflow-fast" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/benchflow-fast/venv \
    PATH=/opt/benchflow-fast/venv/bin:/opt/benchflow/bin:/opt/benchflow/node/bin:/opt/benchflow/js-agents/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        git \
        python3 \
        python3-pip \
        python3-venv \
        tar \
        xz-utils \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv "$VIRTUAL_ENV"

WORKDIR /opt/benchflow-fast/source

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

# Keep mounted tasks and the in-sandbox model proxy reproducible without
# per-rollout pip state. The LiteLLM pin must match LITELLM_VERSION_SPEC in
# src/benchflow/providers/litellm_runtime.py.
RUN pip install --no-cache-dir \
        --index-url https://mirrors.aliyun.com/pypi/simple \
        . \
        'litellm[proxy]==1.91.0' \
        'boto3>=1.40' \
        uv==0.9.7 \
        python-docx==1.1.2

# Route npm through npmmirror so _js_agent_install preinstalls the ACP agents
# fast (the upstream install_cmd has no --registry flag). Placed after the pip
# layer so only the install_agents step rebuilds, not pip install.
ENV npm_config_registry=https://registry.npmmirror.com

# Pre-seed Node from npmmirror so _NODE_INSTALL (hardcoded to nodejs.org in the
# upstream registry) skips its slow cross-border download via its own
# idempotency guard (if [ ! -x .../bin/node ]). BF_NODE_VERSION must track
# registry.py's _NODE_INSTALL pin.
RUN case "$TARGETARCH" in \
        arm64) node_arch=arm64 ;; \
        amd64) node_arch=x64 ;; \
        *) echo "unsupported TARGETARCH: $TARGETARCH" >&2; exit 1 ;; \
    esac \
    && mkdir -p /opt/benchflow/node \
    && curl -fsSLo /tmp/node.tar.xz \
       "https://cdn.npmmirror.com/binaries/node/v22.20.0/node-v22.20.0-linux-${node_arch}.tar.xz" \
    && tar -xJf /tmp/node.tar.xz -C /opt/benchflow/node --strip-components=1 --no-same-owner \
    && rm /tmp/node.tar.xz \
    && /opt/benchflow/node/bin/node --version

COPY images/universal-acp/install_agents.py /opt/benchflow-fast/install_agents.py

# install_agents.py consumes the same AgentConfig install commands used by the
# build path, then verifies exact package pins and the OpenCode routing wrapper.
RUN python /opt/benchflow-fast/install_agents.py \
    && rm -rf /var/lib/apt/lists/* /root/.cache /tmp/*

# ubuntu:24.04 ships a default user at UID 1000; free it so the non-root agent
# account keeps the conventional 1000 (sandbox file ownership stays consistent
# across bind mounts and jobs/ collection).
RUN if id -u 1000 >/dev/null 2>&1; then \
        userdel -r "$(getent passwd 1000 | cut -d: -f1)"; \
    fi \
    && useradd --create-home --uid 1000 --shell /bin/bash agent \
    && mkdir -p /workspace /logs/agent /logs/verifier /logs/artifacts \
    && chown -R agent:agent /workspace /home/agent \
    && chmod 0777 /logs/agent /logs/verifier /logs/artifacts

WORKDIR /workspace

HEALTHCHECK --interval=30s --timeout=20s --start-period=10s --retries=3 \
    CMD ["python", "/opt/benchflow-fast/install_agents.py", "--check"]

CMD ["/bin/sh", "-c", "sleep infinity"]
