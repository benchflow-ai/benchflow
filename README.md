# BenchFlow Fast

BenchFlow Fast（BFF）是一个基于 ACP 的 mounted-only Agent benchmark runner。
它直接运行预构建通用镜像，把 task 提供的 `environment/workspace/` 独立复制后挂载
进容器，不构建 task Dockerfile，必要时通过task setup.sh完成和初始化，全局仅build一次镜像，每次task仅为一次container run。

本项目派生自 [BenchFlow](https://github.com/benchflow-ai/benchflow)，不是 BenchFlow官方发行版。

BFF 使用独立 task 契约，仅支持：

- Apple Container：Apple Silicon macOS；
- Docker：Linux、Windows Docker Desktop/WSL2，以及未使用 Apple Container 的环境。

Daytona、Modal、`auto` provisioning 和 task Dockerfile build 不属于 BFF 支持范围。

## 安装

安装要求 Python 3.12+：

```bash
uv tool install --python 3.12 --upgrade benchflow-fast
bff --version
```

源码开发安装：

```bash
uv sync --locked
uv run bff --help
```

构建当前架构的本地通用镜像：

```bash
BFF_PLATFORMS=linux/arm64 images/universal-acp/build.sh --load
# x86_64 主机改为 BFF_PLATFORMS=linux/amd64
```

多架构发布镜像为
`ghcr.io/zhangle2088/benchflow-fast-acp:<version>`；正式实验优先使用 GitHub
Release 记录的不可变 digest。

## 运行

```bash
uv run bff eval run \
  --tasks-dir /path/to/tasks/offer-letter-generator \
  --agent codex-acp \
  --model gpt-5.4-mini \
  --skill-mode with-skill \
  --sandbox apple-container \
  --runtime-image benchflow-fast-acp:dev \
  --jobs-dir /path/to/wildskill-eval/jobs
```

Docker 只需将 `--sandbox` 改为 `docker`。`bff` 与 `benchflow-fast` 语义相同；不要传
`--provisioning`。每个 rollout 的最终 workspace 位于
`artifacts/workspace/`，setup 审计位于 `setup/`。

## Task 结构

```text
tasks/<task-id>/
  task.md
  environment/
    workspace/          # 必需
    setup.sh            # 可选
    skills/             # 可选，仅 with-skill 注入
  oracle/
  verifier/
```

`task.md` 必须声明绝对、非根的 `sandbox.workdir`。workspace 不得包含 symlink、
特殊文件、oracle、verifier、skills 或 credential。可用
`sandbox.required_executables` 声明镜像必须预装的命令；BFF 会在 setup 和 Agent
启动前探测。

完整安装、task 编写、认证、runtime 选择与故障排查见
[BenchFlow Fast 使用指南](docs/benchflow-fast.md)。架构与发布门槛见
[设计方案](docs/benchflow-fast-design.md)，发布与安装见
[Release](docs/release.md)。

## License

Apache-2.0。保留原 BenchFlow 项目的版权与 attribution。
