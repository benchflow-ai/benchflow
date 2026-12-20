# BenchFlow Fast 使用指南

本文是 BFF 发布支持面的规范文档。仓库中其余 BenchFlow 上游文档可能描述 build、
Daytona 或 Modal；这些能力不属于 BFF。

## 1. 安装与 runtime

BFF 要求 Python 3.12+、`uv`，以及以下 runtime 之一：

- Apple Container 1.1+：仅 Apple Silicon macOS；先执行 `container system start`；
- Docker Engine / Docker Desktop：Linux、Windows/WSL2、macOS 均可。

```bash
uv tool install --python 3.12 --upgrade benchflow-fast
bff --version
```

源码开发安装：

```bash
uv sync --locked
uv run bff --help
```

本地构建通用镜像：

```bash
# Apple Silicon / arm64
BFF_PLATFORMS=linux/arm64 images/universal-acp/build.sh --load

# x86_64 / amd64
BFF_PLATFORMS=linux/amd64 images/universal-acp/build.sh --load

# registry 多架构 manifest
BFF_RUNTIME_IMAGE=ghcr.io/zhangle2088/benchflow-fast-acp:TAG \
  images/universal-acp/build.sh --push
```

默认本地 image reference 是 `benchflow-fast-acp:dev`。正式实验应显式传
`--runtime-image`，并在实验记录中保存不可变 digest。

## 2. BFF task 契约

最小结构：

```text
example-task/
  task.md
  environment/
    workspace/
  verifier/
    test.sh
```

`task.md` 示例：

```yaml
---
name: example-task
sandbox:
  workdir: /workspace
  required_executables: [python, git]
agent:
  timeout_sec: 600
verifier:
  timeout_sec: 120
---
完成 workspace 中描述的任务。
```

规则：

1. `task.md` 和 `environment/workspace/` 必须是真实文件/目录；
2. `sandbox.workdir` 必须是绝对、非根路径，且不能与 `/logs` 重叠；
3. workspace、skills、oracle、verifier 中拒绝 symlink 和特殊文件；
4. workspace 顶层不能包含 `oracle`、`verifier`、`solution`、`tests`、`skills`、
   `.codex`、`.claude`、`.config`、`.aws`、`.azure`、`.docker` 或 `.ssh`；
5. BFF 忽略 task Dockerfile，不接受 compose 或 pre-compose hook；
6. `environment.setup_commands` 不属于 BFF 契约，改用 `environment/setup.sh`；
7. 每个 rollout 使用 workspace 独立副本，task 源文件不会被修改。

`environment/skills/` 只在 `--skill-mode with-skill` 时注入；no-skill 运行不会挂载
该目录。普通 Agent 阶段不会上传 oracle 或 verifier；Agent 断开且 credential 删除
后才上传 verifier。

## 3. setup.sh

可选的 `environment/setup.sh` 在通用镜像启动后、Agent credential 注入前以 root
执行，当前工作目录是 `sandbox.workdir`。

```sh
#!/bin/sh
set -eu
python -m pip install --no-cache-dir small-task-dependency==1.2.3
mkdir -p output
```

使用 `--setup-timeout SECONDS` 设置独立预算，默认 300 秒。setup 失败或超时后
不会启动 Agent，`result.json.error_category` 为 `sandbox_setup`。有 setup 的 rollout
会保存：

```text
setup/
  metadata.json   # hash、状态、退出码、起止时间、耗时、timeout
  stdout.log
  stderr.log
```

`config.json` 和 `result.json` 同时记录 `setup_hash`。setup 不应输出 secret，也不应
安装体积大或不稳定的系统依赖；稳定通用依赖应进入通用镜像。

## 4. 运行与结果

```bash
# Apple Container
uv run bff eval run \
  --tasks-dir tasks/example-task \
  --agent codex-acp --model MODEL \
  --skill-mode no-skill \
  --sandbox apple-container \
  --runtime-image benchflow-fast-acp:dev \
  --jobs-dir wildskill-eval/jobs

# Docker：mounted 语义完全相同
uv run bff eval run \
  --tasks-dir tasks/example-task \
  --agent codex-acp --model MODEL \
  --skill-mode with-skill \
  --sandbox docker \
  --runtime-image benchflow-fast-acp:dev \
  --jobs-dir wildskill-eval/jobs
```

`bff` 和 `benchflow-fast` 固定使用 mounted。传 `--provisioning` 会直接报错；非法
task 会在 Agent 启动前以 `BFF task contract validation failed` 说明所有已发现问题。

结果保留 BenchFlow 的 `result.json`、`summary.json`、trajectory、usage 和 verifier
结构，并增加：

- `runtime`、`runtime_image`；
- `workspace_hash`、`setup_hash`；
- `agent_version`；
- `artifacts/workspace/` 最终工作区。

## 5. Agent 认证

通用镜像预装 Codex ACP、Claude Agent ACP 和 OpenCode。每次 rollout 仍解析完整
AgentConfig，但不会在运行时安装 Agent binary。

- API key：在宿主进程导出目标 Agent/provider 所需变量；
- Codex subscription：先在宿主执行 `codex --login`；
- Claude subscription：先执行 `claude login`；
- OpenCode provider 登录：先执行 `opencode auth login`。BFF 只把本次 model
  对应的 provider 凭据复制到临时 Agent home，不复制同一 auth store 中的其他 key；
- OpenCode：按所选 provider 导出对应 key 和 model 配置。

BFF 只把当前 Agent 必需的 credential 复制进临时 Agent home，不挂载宿主完整 home。
verifier 前与中断清理时都会优先删除 credential。真实实验前应使用同一 key 和同一
model 做一次最小 provider 请求，确认 key 实际有效。

## 6. 故障排查

- `runtime image is missing or invalid`：传入有效 `--runtime-image`；
- `environment/workspace is missing`：建立真实目录，不能使用 symlink；
- `required executable ... is absent`：把稳定依赖加入通用镜像，或减少 task 能力需求；
- `BFF setup timed out`：查看 `setup/metadata.json` 和日志，必要时提高
  `--setup-timeout`；
- Docker daemon 未运行：启动 Docker Desktop/Engine，再执行 `docker info`；
- Apple Container service 未运行：执行 `container system start`；
- bind mount 权限失败：确认宿主 workspace 所在目录允许 Docker Desktop 文件共享，
  并避免只读或特殊文件；
- Agent 鉴权错误：先验证实际 key/subscription，再检查对应 rollout 日志；不要只看
  `.env` 是否存在；
- 中断后检查：确认没有残留 `bf_*` Apple container 或带当前 compose project label
  的 Docker container，并扫描 artifacts 确认没有 credential。
