# BenchFlow Fast 设计方案

状态：Phase 2 发布验收已完成；Phase 3 进行中

日期：2026-08-03

上游基线：`benchflow-ai/benchflow@cf656179`

## 1. 定位

BenchFlow Fast（BFF）是一个 mounted-only 的 Agent benchmark runner：

- 使用预构建通用镜像，不为每个 task 构建临时镜像；
- task 作者直接提供 Agent 可见的 `environment/workspace/`；
- 每次 rollout 将 workspace 复制到独立临时目录并挂载进容器；
- Agent 预装于通用镜像，运行时只处理 setup、认证、skills 和 ACP 启动；
- 复用 BenchFlow 的容器抽象、Agent/ACP、trajectory、oracle、verifier、计分和 artifacts；
- 使用独立的 BFF task 契约，不承诺与上游 BenchFlow task 或完整运行流程兼容。

BFF 只支持以下 runtime：

- Apple Container：macOS，Phase 1；
- Docker：Linux、Windows Docker Desktop/WSL2 及其他没有 Apple Container 的环境，Phase 2。

Daytona 和 Modal 的上游代码可以暂时保留以降低合并成本，但不纳入 BFF 的适配、
验收或发布支持范围。

BFF 不支持 `auto`，不执行 task Dockerfile build，也不从 mounted 回退到 build。
task 不满足 BFF 契约时必须明确报错并停止。

## 2. 项目与命令

- GitHub：<https://github.com/zhangle2088/benchflow-fast>
- Python distribution：`benchflow-fast`
- Python import package：暂时保留 `benchflow`
- 支持的命令：`bff`、`benchflow-fast`

两个命令语义相同，始终使用 mounted 流程：

```bash
bff eval run \
  --tasks-dir tasks/offer-letter-generator \
  --agent codex-acp \
  --model gpt-5.4-mini \
  --skill-mode with-skill \
  --sandbox apple-container
```

用户只选择 runtime 和通用镜像，不选择 provisioning 策略：

```text
--sandbox apple-container|docker
--runtime-image <image-ref>
```

当前代码中的 `bench`、`benchflow`、`build`、`auto` 和 `--provisioning` 属于早期兼容
实现或上游遗留，不再是目标设计。Phase 2 将使 BFF 入口固定为 mounted；是否继续保留
上游命令源码，不影响 BFF 的支持边界。

## 3. BFF task 契约

BFF task 直接提供 workspace，不需要 Dockerfile：

```text
tasks/<task-id>/
  task.md
  environment/
    workspace/          # 必需；Agent 启动时可见的完整初始工作区
    setup.sh            # 可选；Phase 2
    skills/             # 可选；仅 with-skill 时注入
  oracle/
  verifier/
```

`environment/workspace/` 是 task 数据的一部分，由 benchmark 作者构造。BFF 不解析
Dockerfile、不猜测 `COPY` 结果，也不生成第二套 workspace。

task 通过 `sandbox.workdir` 声明容器挂载目标：

```yaml
sandbox:
  workdir: /root
```

基本约束：

1. `environment/workspace/` 必须存在且为真实目录；
2. `sandbox.workdir` 必须是绝对、非根路径；
3. 每个 rollout 使用 workspace 的独立副本，不能修改 task 源文件；
4. workspace 以读写方式挂载到 `sandbox.workdir`；
5. workspace 不得包含 oracle、verifier、认证或 task skills；
6. symlink、设备文件和越界路径必须拒绝；
7. task 需要的稳定基础依赖必须由通用镜像提供；
8. 少量 task 专属初始化可以放入 `setup.sh`；
9. 无法由通用镜像和受控 setup 满足的 task 不属于 BFF 支持范围。

`offer-letter-generator` 的环境结构为：

```text
environment/
  workspace/
    employee_data.json
    offer_letter_template.docx
  skills/
    docx/
      SKILL.md
```

BFF 将临时 workspace 挂载到 `/root`，生成的 `offer_letter_filled.docx` 会回写到
该临时目录，并在 rollout 结束时保存到 artifacts。

## 4. Fail-fast task 契约校验

每次运行必须先做 mounted task 契约校验。它只判断 task 是否可以在 BFF 中运行，
不选择 build 路径，也不执行 fallback。

容器启动前检查：

- workspace、workdir 和 setup 文件是否合法；
- workspace 是否包含 symlink、特殊文件或禁止内容；
- runtime image 和 sandbox 是否支持 bind mount；
- task 声明的基础能力是否在当前 runtime profile 中可用；
- skills、oracle 和 verifier 是否能按阶段隔离。

必要时可在通用镜像启动后、Agent 启动前执行只读 runtime probe，确认要求的命令、
语言版本或服务能力存在。任何检查失败都必须给出具体原因并停止，例如：

```text
BFF task contract validation failed:
- environment/workspace is missing
- sandbox.workdir is not configured
- required executable 'libreoffice' is absent from the runtime image
```

显式错误属于 task/environment 配置失败，不应归类为 Agent 能力失败。

## 5. Mounted rollout

每次 rollout 在本机临时磁盘创建独立 workspace：

```text
/private/tmp/benchflow-fast/<task-id>-<random>/
  workspace/
```

运行流程：

```text
校验 BFF task 契约
→ 复制 workspace 到临时目录
→ 启动通用镜像并挂载 workspace
→ 执行 setup
→ 准备容器内 Agent home
→ 注入最少认证和允许的 skills
→ 启动 ACP Agent
→ 收集 trajectory 和 usage
→ 停止 Agent并移除认证
→ 注入并运行 verifier
→ 保存 workspace、结果和日志到 jobs/
→ 删除容器和临时目录
```

不得挂载整个 task 根目录。Agent 阶段看不到 `oracle/`、`verifier/`；no-skill
阶段也看不到 `environment/skills/`。

实验结果统一保存到 `wildskill-eval/jobs/`。`/private/tmp` 只保存 rollout 临时 workspace
和可丢弃缓存，不保存最终实验结果。

## 6. 通用镜像与 runtime

通用镜像定义在 `images/universal-acp/Dockerfile`。当前 Phase 1 镜像目标为
`linux/arm64`，包含：

- Ubuntu、Python、Node、Git、curl 和证书；
- BenchFlow ACP 运行文件；
- `@agentclientprotocol/codex-acp@0.0.45`；
- `@agentclientprotocol/claude-agent-acp@0.40.0`；
- `opencode-ai@1.17.20` 和上游 `opencode-proxy`；
- `uv==0.9.7`、`python-docx==1.1.2`；
- 非 root Agent 用户、健康检查和版本清单。

OpenCode 通过自身的 `opencode acp` 提供 ACP。`opencode-proxy` 只负责启动前的
provider/model 路由，不替代 BenchFlow ACP 层。

镜像不得包含 task 数据、skills、oracle、verifier 或真实认证。稳定且通用的依赖
进入镜像；少量 task 专属依赖由 setup 安装。依赖过重、需要 GPU、多容器、特殊
内核能力或与通用镜像冲突的 task 应在契约校验时拒绝。

Phase 2 使用同一 mounted 语义增加 Docker runtime，并准备 `linux/arm64` 和
`linux/amd64` 通用镜像。Docker 支持指“运行预构建镜像并挂载 workspace”，不包括
构建 task Dockerfile。

## 7. Setup

Phase 1 暂时复用现有 `environment.setup_commands`。Phase 2 统一支持可选的
`environment/setup.sh`，在容器启动后、Agent 启动前执行。

setup 适合：

- 安装少量 task 专属 Python/Node 依赖；
- 创建目录和调整 workspace 权限；
- 编译少量 workspace 文件；
- 初始化配置、数据库或轻量服务。

setup 不构建或保存新镜像；容器销毁后其改动一并消失。

Phase 2 为 setup 增加：

- 独立 timeout：与容器启动和 Agent 执行 timeout 分离；
- `setup_hash`：记录脚本内容 SHA-256，用于实验复现；
- 独立日志：保存 stdout、stderr、退出码、起止时间和耗时；
- fail-fast：setup 失败或超时后不启动 Agent，并标记为 setup/environment failure。

## 8. Agent、skills 与认证

Agent binary 已预装于通用镜像，但每次 rollout 仍必须解析完整 AgentConfig：

```text
resolve AgentConfig = always
install Agent binary = never during rollout
```

BFF 继续复用上游逻辑处理：

- provider 和模型路由；
- credential files 和订阅登录文件；
- skill paths 和 no-skill/with-skill 策略；
- Web policy；
- MCP 和 ACP launch 配置；
- trajectory 和 usage。

每次 rollout 使用临时 Agent home，只注入当前 Agent 必需的文件。不得挂载宿主机
完整的 `~/.codex`、`~/.claude` 或其他真实 home，也不得把认证写入 artifacts 和日志。

## 9. Verifier 隔离

Agent 阶段不得访问 oracle 或 verifier。Agent 结束后先停止 ACP 进程并移除认证，
再上传 verifier，执行 BenchFlow 已有的 hardening 和评分逻辑。

允许在同一临时容器中先后运行 Agent 和 verifier，但 verifier 文件只能在 Agent
结束后出现。workspace 是两阶段共享的评测状态。

## 10. Trajectory 与结果

BFF 保留 BenchFlow 的 `jobs/`、`result.json`、`reward.txt`、`summary.json`、
trajectory 和 usage 结构，并增加实际 runtime 信息：

```json
{
  "runtime": "apple-container",
  "runtime_image": "ghcr.io/zhangle2088/benchflow-fast-acp@sha256:...",
  "workspace_hash": "sha256:...",
  "setup_hash": "sha256:...",
  "agent_version": "..."
}
```

`runtime_image` 应记录实际 image reference；正式发布后优先记录不可变 digest。

task 功能验收必须保存完整 ACP trajectory、workspace 输出、verifier reward、timing
和可用的 token usage。`trajectory/llm_trajectory.jsonl` 是 provider 请求/响应审计和
训练数据导出的门槛，不是 task 功能验证或 BFF 首次发布的阻塞条件。

使用 Codex/Claude host subscription 时，Agent 直接访问 provider 并跳过 LiteLLM，
可能只有 ACP native usage 而没有 `llm_trajectory.jsonl`。需要训练数据时再使用有效
API key 经过 usage proxy 重跑，并单独通过 `bff-experiment-review` 训练数据门槛。

## 11. 实施阶段

### Phase 1：Apple Container MVP（已完成）

已完成：

- 注册 `bff`、`benchflow-fast`；
- 实现 workspace 校验、复制、Apple Container bind mount 和结果回收；
- 构建并健康检查 arm64 通用镜像；
- mounted 模式跳过 Agent binary installation，保留 AgentConfig、认证和 skills；
- 接入 no-skill/with-skill、ACP trajectory、verifier 隔离和 credential 清理；
- 建立 `sci-eval`（现已更名为 `wildskill-eval`）并改造 `offer-letter-generator`。

真实运行已确认：

- mounted oracle reward 为 `1`；
- Codex no-skill rollout reward 为 `1`，46,154 tokens；
- Codex with-skill rollout reward 为 `1`，88,576 tokens；
- 两次环境准备时间均为 `0.7s`，没有构建 task image；
- 输出均回收到 `artifacts/workspace/offer_letter_filled.docx`；
- no-skill 未访问 task skill，with-skill 只读取 `/skills/docx/SKILL.md`；
- Agent 未访问 oracle/verifier 路径，未发现 reward hacking 或 secret 泄漏；
- SIGINT canary 确认 credential、容器和临时目录能够清理；
- 当前通用镜像 index digest 为
  `sha256:de7a0b3d5b7519f1966952ab5f8616e73e43a8f78b85b3d62b2db4bfb21c0465`。

Phase 1 的早期代码仍保留 build/auto/provisioning 兼容结构；Phase 2 按新的
mounted-only 定位完成收敛。

### Phase 2：发布准备（已完成）

已完成：

1. 将 BFF 入口收敛为 mounted-only，删除 `auto`、fallback 和 task Dockerfile 假设；
2. 实现统一的 fail-fast BFF task 契约校验和可解释错误；
3. 实现 `environment/setup.sh`、独立 timeout、hash、日志和失败分类；
4. 增加 Docker mounted runtime，验证 Linux 容器路径、权限、bind mount 和清理；
5. 构建并验证 arm64/amd64 通用镜像；
6. 使用同一个 `offer-letter-generator` 完成 Codex、Claude Code 和 OpenCode 的
   no-skill/with-skill 真实运行；
7. 在 Apple Container 和 Docker 上验证 oracle、Agent、verifier、输出回收、skills
   隔离、credential 清理和中断清理；
8. 增加 setup 成功、setup 失败/超时和非法 task 契约的验收场景；
9. 更新安装、task 编写、runtime 选择、认证和故障排查文档。

真实运行已确认：

- OpenCode + DeepSeek V4 Flash 的 no-skill 和 with-skill reward 均为 `1`；
- Claude Code + GLM 5.2 的 no-skill 和 with-skill reward 均为 `1`；
- Codex + `gpt-5.4-mini[xhigh]` 的 no-skill reward 为 `1`，41,207 tokens；
- Codex + `gpt-5.4-mini[xhigh]` 的 with-skill reward 为 `1`，39,209 tokens；
- Codex 两条正式运行均使用 Apple Container，分别耗时 379.2s 和 318.9s；
- no-skill 未暴露 task skill，with-skill 明确读取 `/skills/docx/SKILL.md`；
- Apple Container 和 Docker 上的 oracle、verifier、输出回收、skill 隔离、
  credential 清理和中断清理均已验证；
- setup 成功、失败、超时和非法 task 契约 fixture 均已验收；
- arm64/amd64 通用镜像均已构建并通过实际运行验证。

Phase 2 的发布门槛：

- BFF task 不需要 Dockerfile；
- 不存在 mounted→build 自动回退；
- 非法 task 在 Agent 启动前明确失败；
- Apple Container 和 Docker 使用相同 workspace-first 语义；
- Codex、Claude Code、OpenCode 均至少完成 no-skill 和 with-skill 真实运行；
- setup 的成功、失败、超时和日志均可审计；
- task 输出、verifier、认证和清理流程完整。

首发前不要求扩展更多正式 benchmark task，也不要求生成训练级
`llm_trajectory.jsonl`。`offer-letter-generator` 加少量专用验收 fixture 足以覆盖发布门槛。

Phase 2 的所有发布门槛已通过。Codex 正式运行使用 host subscription
直连，因此只有完整 ACP trajectory 和 `agent_native_acp` usage，没有
`llm_trajectory.jsonl`，相应 `results.jsonl` 正确标记为 `training_ready=false`。
这不阻塞 BFF 首次发布，但这两条 rollout 不作为可发布的训练数据。

### Phase 3：PR 与发布（进行中）

Phase 2 已验收完成。Phase 3 本地发布准备已完成：

1. 项目级 skills 收敛为精简的 `bff`、`bff-adapter`、
   `bff-experiment-review` 和 `bff-release`；
2. 公共入口只保留 `bff`、`benchflow-fast` 和 mounted-only `eval run`；
3. 删除公开 build/auto、Daytona、Modal、AgentCore extras，以及对应的上游
   internal-preview 和集成发布工作流；
4. 更新 BFF CLI、安装、release、changelog、citation 和文档入口；
5. 准备 tag 驱动的 PyPI、GitHub Release 和 `linux/arm64`、`linux/amd64`
   GHCR 联合发布工作流。

后续步骤：

1. 提交当前 `feature/mounted-runtime` 短期分支并创建 GitHub PR；
2. 完成人工 review 后合并，不直接推送或 force-push `main`；
3. 在合并 commit 上创建发布 tag，记录 GHCR digest，并确认 Python package、
   GitHub Release 和冷安装结果。

## 12. 发布后路线图

以下内容不阻塞首次发布：

- 扩展更多文件型和服务型 task；
- runtime profiles；
- `bff run` 薄包装；
- 更多 Agent、provider 和模型；

## 13. 上游维护与风险

- 定期同步 `upstream/main`，但不追求完整命令和 task 格式兼容；
- 自定义逻辑集中在 task 契约、workspace materializer、mounted runtime 和小型 hook；
- 上游 build、Daytona、Modal 代码若保留，只视为内部遗留，不构成支持承诺；
- 保留 Apache-2.0 LICENSE、原项目版权和 attribution；
- README 明确说明 BFF 不是 BenchFlow 官方发行版，且使用独立 task 契约；
- runtime metadata、镜像 digest、workspace hash 和 setup hash 用于保证实验可比性；
- 挂载、skills、oracle/verifier 和 credential 隔离必须 fail closed，不能为兼容性
  静默暴露额外文件或切换执行路径。
