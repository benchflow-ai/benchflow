---
name: bff-experiment-review
description: 审计现有 BenchFlow Fast rollout 轨迹和实验产物的运行健康度、隔离性、来源可追溯性及训练数据就绪情况。仅当用户明确要求审查轨迹、失败或超时的运行、skill 泄漏、验证器隔离、奖励劫持或实验可发布性时使用。不要用于普通代码审查或发布准备。
---

# BFF 实验审查

### Rollout 运行健康度

满足以下条件时，rollout 在运行层面是健康的：

- `result.json` 可解析，并能识别任务、Agent、模型、运行时、耗时、奖励和终止状态；
- `trajectory/acp_trajectory.jsonl` 足够完整，能够还原 Agent 的尝试过程；
- Agent 收到了预期的提示词和工作区；
- 验证器、oracle、凭证和任务 skill 在各阶段之间保持隔离；
- Agent 完成或超时后，验证器对同一个工作区进行了评分；
- 失败被归类为 Agent 能力、契约/配置、运行时、提供商或验证器故障。

答案错误仍可能是一次健康的 `fail`。提供商、凭证、挂载、运行时或验证器故障
不属于 Agent 失败。

## 快速排查

按以下顺序检查每个 rollout；一旦确定原因，就停止展开更多产物：

1. 读取 `result.json`，检查终止状态、奖励、错误类别、skill 模式、工具调用次数、token 用量和各阶段耗时。
2. 读取 `verifier/test-stdout.txt` 和 `verifier/ctrf.json`，确认具体评分原因。不要只根据奖励推断原因。
3. 如果存在 `trajectory.html`，先打开它；然后使用`trajectory/acp_trajectory.jsonl` 还原便于人工阅读的尝试过程。
4. 仅当需要核对精确的系统提示词、工具参数、提供商响应或用量来源时，才检查`trajectory/llm_trajectory.jsonl`。
5. 读取 `results.jsonl`，检查 `training_ready`、截断情况、停止条件和标准化训练记录。
6. 仅当验证器与轨迹不一致，或最终产物本身对诊断很重要时，才检查`artifacts/workspace/`。

尽早建立一张紧凑的对比表，包含任务、Agent、模型、运行时、skill 模式、奖励、
验证器通过/失败用例、工具调用、skill 调用、token 和各阶段耗时。应优先使用有针对性的 `jq` 和 `rg` 查询，而不是输出大段 JSONL 记录。优先使用 `trajectory/` 下的标准化轨迹；只有调查导出差异时才使用 `agent/acp_trajectory.jsonl`。

## 审查流程

1. 按任务、Agent、模型、skill 模式、trial 和运行时列出用户要求的矩阵，标记缺失、重复、过期和当前有效的槽位。
2. 检查原始配置、结果、轨迹、验证器和训练记录产物。不要把汇总计数作为唯一证据。
3. 检查 no-skill 运行是否泄漏任务 skill，并检查 with-skill 运行是否有预期的注入证据。
4. 检查路径、挂载、工作区哈希、运行时镜像/摘要、setup 哈希、凭证隔离和验证器时序。

## 常见误判

- 区分 `test-stdout.txt` 中参数化的 pytest 用例与 `ctrf.json` 中汇总的逻辑测试函数；两者数量不同时，应同时报告。
- 应通过 Agent 的系统提示词和实际 skill 调用证明 skill 注入或泄漏。目录名称和请求的配置不足以构成证据。
- 将差异归因于 skill 模式之前，应比较任务摘要、初始工作区哈希、模板/数据哈希、Agent 版本、模型和运行时。
- 将总耗时拆分为环境准备、Agent 准备、Agent 执行和验证器耗时。没有轨迹证据支持时，不要把准备阶段或验证器的耗时差异归因于 Agent 或 skill。
- 检查 Agent 的自验证是否覆盖了与其实现相同的文档、文件或状态范围。共同盲区可能导致错误的成功判断。
- 对于 DOCX 任务，原始 XML 正则搜索可能漏掉被拆分到多个 Word run 中的占位符。优先采用可递归检查文档结构的验证器证据。
- 将可变的运行时镜像标签、缺失的镜像摘要、空的 setup 哈希或缺失的环境清单视为可复现性警告；不要自动将其归类为 Agent 失败。
- 单次配对 trial 只能作为机制证据，不能用于估计总体成功率效应。奖励为二元值时，应检查用例级失败。

