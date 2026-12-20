# benchflow-fast

基于 ACP 的 Agent benchmark 项目，文档位于 [`docs/`](./docs/)。

## 工作原则

- 使用中文沟通，说明保持简洁。
- 只处理用户明确要求的范围，保留无关的现有改动。
- BFF 只支持 Apple Container（Phase 1）和 Docker（Phase 2），不适配 Daytona 或 Modal。
- 未经明确要求，不提交代码、不推送分支、不创建 PR。
- 禁止 force-push 到 `main`。

## 测试

- 默认不运行任何测试、lint、类型检查或全量验证。
- 默认不新增、删除或修改测试代码。
- 只有用户明确要求测试时，才运行或修改相关测试，并尽量限制在最小范围。

## 实验

- 默认使用模型支持的最高推理强度。
- 运行前确认实际使用的 API key 有效；不要仅依据 `.env` 中的值判断。
- 实验结果优先保存到 `wildskill-eval/jobs/`，不要写入源码目录。
- 审计 task trajectory 时使用 `.agents/skills/benchflow-experiment-review`
  中的 `bff-experiment-review`。
