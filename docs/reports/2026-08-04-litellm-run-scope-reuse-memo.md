# LiteLLM Run 级复用备忘录

日期：2026-08-04  
状态：暂缓实施，保留后续重启入口

## 背景

当前 BFF 支持一次 evaluation job 运行一个或多个 task，也支持通过
`--concurrency` 并行调度 task。但每个 task attempt 都会创建独立
`Rollout`，需要 LiteLLM 时由该 `Rollout` 启动 proxy，并在
`Rollout.cleanup()` 中停止。

因此，N 个需要 LiteLLM 的 task、每个执行一次时，会产生 N 次 LiteLLM
冷启动；trial 或 retry 会继续增加启动次数。并发只会让多个独立 proxy
同时启动，不会减少总启动次数。

已有实验中，`endpoint_kind=host`、`usage_source=provider_response` 的
`agent_setup` 明显长于 agent-native 路径。观察到的 LiteLLM 路径约为
37–89 秒，部分记录更长；agent-native 路径约为 0.6–2.0 秒。当前
`agent_setup` 同时包含 LiteLLM 准备和 ACP 连接，尚不能精确拆分两者。

## 暂定结论

将 LiteLLM 生命周期从 rollout 级提升到 run 级有实际价值，尤其适用于：

- 一个 agent/model 实验单元包含 10–20 个 task；
- task 使用 provider key，经 LiteLLM 获取 usage 和 LLM trajectory；
- 同一实验单元内需要重复执行 no-skill/with-skill 或多个 trial；
- LiteLLM 冷启动成为批量实验的显著固定开销。

对 `endpoint_kind=agent_native` 的实验没有直接收益，因为这些实验不会启动
LiteLLM。例如现有 Codex + GPT subscription/native-auth 记录属于此类。

## 建议的 Run 单元

第一版采用保守边界：

```text
Run 单元 = Agent + Model/Route + Skill Mode + Runtime + Provider 凭据集合
```

同一个 Run 单元内：

1. 启动一次 LiteLLM；
2. 串行或并行执行多个相互隔离的 task rollout；
3. task 结束时仅结束 Agent、ACP session、容器和该 task 的轨迹采集；
4. 不停止共享 LiteLLM；
5. Run 单元全部结束后统一停止 LiteLLM。

保守方案下，10 个 task 的一个 skill arm 从 10 次冷启动降为 1 次；两个
skill arm 分别运行时从 20 次降为 2 次。

后续若实现按 rollout 隔离的 skill gate 和 callback 路由，可让同一
agent/model 的 no-skill 与 with-skill 共用一个 LiteLLM，使 20 个 rollout
只冷启动一次。

## 当前并行模型

BFF 当前使用 `asyncio.Semaphore(concurrency)` 限制同时运行的 task 数量，
并通过 `asyncio.gather()` 调度。每个 task 独立拥有：

- Container；
- Agent 进程；
- ACP session；
- Workspace；
- Verifier；
- LiteLLM runtime（仅需要时）。

若改为 Run 级复用，Container、Agent、ACP、Workspace 和 Verifier 仍按
rollout 隔离，只有 LiteLLM proxy 由 Run 单元共享。

例如 10 个 task、`concurrency=4`：

```text
当前：总计启动 10 个 LiteLLM，最多同时存在 4 个。
改后：总计启动 1 个 LiteLLM，最多 4 个 Agent 并发访问它。
```

## 不能直接复用的状态

当前 LiteLLM runtime 带有明显的单 rollout 假设，至少包括：

- `config_key` 包含 rollout `session_id`；
- runtime 对象只记录一个 `session_id` 和 `agent_name`；
- callback log 和 live trajectory writer 对应一个 rollout；
- token、cost、provider error 从整个 callback log 汇总；
- OpenCode skill catalog gate 使用进程级状态；
- required skill 名称通过 proxy 进程环境变量注入；
- `Rollout.cleanup()` 默认停止 provider runtime。

即使 task 串行执行，也必须在 task 边界正确重置上述状态。并行共享时还必须
为每个 rollout 提供可信身份，避免轨迹、usage 和 skill gate 串线。

## 推荐改造步骤

### 第一阶段：补充计时

将 `agent_setup` 至少拆分为：

```text
litellm_setup
acp_connect
agent_setup（两者合计，保留兼容）
```

同时在 job summary 中记录 Run 级 `litellm_warmup`，避免复用后隐藏基础设施
成本。

### 第二阶段：串行 Run 级复用

- 由 `Evaluation` 创建并拥有 LiteLLM runtime；
- `Rollout` 接收外部 runtime 和 `provider_runtime_owned=False`；
- task 开始时切换 rollout ID、轨迹路径、日志 offset 和 usage 统计；
- task cleanup 只 flush 当前 rollout，不停止共享 runtime；
- `Evaluation` 在 `finally` 中停止 runtime；
- proxy 异常时重启，并将受影响 task 分类为基础设施故障。

### 第三阶段：并行 Run 级复用

- 为每个 rollout 签发独立 proxy token，或注入不可伪造的 rollout ID；
- callback 按 rollout ID 分流到不同的 `llm_trajectory.jsonl`；
- token、cost、provider error 按 rollout 独立聚合；
- skill catalog gate 改为按 rollout 保存状态；
- 确保一个 rollout 结束不会截断其他正在运行 rollout 的日志；
- 增加共享 proxy 健康检查、故障恢复和背压监控。

### 可选阶段：小型代理池

高并发下，一个 proxy 可能成为瓶颈或单点故障。可增加：

```text
--litellm-scope rollout|run
--litellm-pool-size 1|2|4
```

小型池可以在冷启动摊销、吞吐和故障隔离之间折中。

## 验收条件

重启该改造时，至少验证：

- N 个兼容 task 的 LiteLLM 启动次数从 N 降为 1；
- 每个 rollout 的 LLM trajectory、token、cost 和 error 可独立还原；
- no-skill rollout 不可见 task skill；
- with-skill rollout 的预期 skill catalog 有明确注入证据；
- 并行 rollout 之间没有日志、session、凭据或 skill gate 串线；
- shared proxy 崩溃被归类为 runtime/provider 基础设施问题；
- reward 和 verifier 行为与 rollout 级 proxy 基线一致；
- job summary 同时报告共享 warmup 成本和每个 task 的 ACP setup 成本。

## 重新启动本议题的条件

满足以下任一情况时，建议重新评估并实施：

- LiteLLM 路径的常规实验扩大到每个 cell 10 个以上 task；
- `agent_setup` 在总运行时间中占比显著；
- 并发冷启动导致明显的 CPU、内存、端口或健康检查压力；
- 需要频繁运行 agent/model/skill 对照矩阵；
- LiteLLM 冷启动波动影响实验吞吐或运行稳定性。

## 相关代码位置

- `src/benchflow/evaluation.py`：task 发现、并发调度、每 task 创建 Rollout；
- `src/benchflow/rollout/__init__.py`：connect、provider runtime 所有权与 cleanup；
- `src/benchflow/providers/litellm_runtime.py`：proxy 启停、复用 key、live capture；
- `src/benchflow/providers/litellm_logging.py`：callback、usage 和 skill catalog gate；
- `src/benchflow/providers/litellm_config.py`：单 route LiteLLM 配置。

本备忘录仅记录设计方向；当前不修改实现、默认行为或测试。
