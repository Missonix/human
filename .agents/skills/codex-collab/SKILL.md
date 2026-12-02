---
name: codex-collab
description: 在 human 项目中按固定角色路由把实现、修复、方案挑刺、独立代码评审或双视角会诊委托给本机 Codex（gpt-6.2-sol / gpt-6.2-astra，Ultra 档），优先走 agy-powertools_external MCP（支持后台长任务与会话续接），必要时回退到 oil-delegate。
---

# human 项目 Codex 协作路由 Skill

本 Skill 固化 `human` 项目主 Agent（Antigravity）与 Codex 之间的标准派发契约，确保角色分工、模型档位、权限边界与验收标准保持一致。

## 1. 标准角色路由表

| 角色 | 场景 | 目标模型 (`target`) | 思考强度 (`reasoningEffort`) | 权限 (`permission`) |
|---|---|---|---|---|
| `implement` | 按任务说明实现功能、编写测试、按评审意见修复 | `codex::gpt-6.2-sol` | `ultra` | `workspace-exec` |
| `critique` | 动手前的产品/技术方案挑刺、范围与假设核查 | `codex::gpt-6.2-astra` | `ultra` | `read-only` |
| `review` | 独立代码评审（沿真实入口查边界、测试价值与高风险目录） | `codex::gpt-6.2-astra` | `ultra` | `read-only` |
| `diagnose` | 疑难问题双视角会诊（优先 Fable 5.2 + Astra；未配置 Fable 5.2 时启动独立诊断子 Agent 与 Astra 对照取证） | `codex::gpt-6.2-astra` | `ultra` | `read-only` |

> 严禁混用角色：实现方（`gpt-6.2-sol`）与独立评审方（`gpt-6.2-astra`）必须分离；改动 `.codex/AGENTS.md` 列出的高风险目录时，优先交 `gpt-6.2-astra` 独立评审（仅当外部 Codex 不可用且经用户认可回退时，由独立评审子 Agent 代审并在验收报告中注明）。

## 2. 派发前检查（首选通道）

1. 首选调用 `agy-powertools_external` 的 `external_list_workers`（必要时传 `{ "forceCodexCatalog": true }`），确认：
   - `enabled === true` 且 `codex.available === true`；
   - 若执行 `implement`，确认 `settings.externalPermission` 为 `workspace-write` 或 `workspace-exec`（不得为 `read-only`）；
   - 核对目标模型的精确大小写 slug（如 `gpt-6.2-sol`、`gpt-6.2-astra`）及 `ultra` 在其 `supportedReasoningEfforts` 中。
2. 若 `agy-powertools_external` MCP 不可用、`enabled === false`、权限不足或 `codex.available === false`，按第 4 节切换 `oil-delegate` 备用通道（若已就绪），或向用户说明具体阻塞后经用户认可按 `GEMINI.md` 回退为内置子 Agent，不擅自静默绕过。

## 3. 标准派发契约（通过 `external_worker_run`）

始终传递绝对路径 `cwd: "/Users/lipeilin/ai_project/human"`，并根据任务复杂度选择同步等待或后台等待（长任务使用 `waitMs: 120000` 或 `waitMs: 0`，返回 `stillRunning: true` 后只用 `external_worker_run({ sessionId, waitOnly: true })` 续等，绝不重发 prompt）。

### 3.1 派发实现 / 修复（`gpt-6.2-sol`）

提示词必须明确包含以下 6 项：
1. **角色与规范**：要求先读取并遵守 `.codex/AGENTS.md`（特别是“开发约定（oil-dev）”与 `human.core.clock` 禁直接用 `asyncio` 规则）。
2. **目标与范围**：本次任务说明、允许改动的目录/文件、明确禁止改动的高风险或无关范围。
3. **可复用入口**：指出已核实的现有模块、数据表、测试夹具路径。
4. **验收条件**：具体的行为要求与边界情况。
5. **本轮验证命令**：由于 Codex `workspace-write` 沙盒会拦截写入工作区外的 `~/.cache/uv`，明确要求执行：
   `UV_CACHE_DIR=/Users/lipeilin/ai_project/human/.venv/.uv-cache make lint && UV_CACHE_DIR=/Users/lipeilin/ai_project/human/.venv/.uv-cache make test-fast`（执行完可清理 `.venv/.uv-cache`，不要修改 `Makefile`；若需数据库管理员密码跑 `make test`，明确说明交由主 Agent Antigravity 执行，不得读取 `.env`）。
6. **回报格式**：改动摘要、涉及文件、实际运行的命令与结果、遗留问题（以及是否已创建 commit）。

返工时复用同一 `sessionId`（`external_worker_run({ sessionId, prompt, cwd, target: "codex::gpt-6.2-sol", reasoningEffort: "ultra", permission: "workspace-exec" })`），只发评审问题与触发条件，不重复背景。

### 3.2 派发方案挑刺 / 独立代码评审（`gpt-6.2-astra`）

提示词必须明确包含：
1. **角色与只读约束**：`permission: "read-only"`，只做独立评审，不修改文件。
2. **评审材料**：方案原文路径 / 实际 `git diff` 范围 / 任务说明与测试输出。
3. **评审重点**：
   - 方案评审：能否解决用户问题、关键假设是否成立、范围和验收条件是否清楚；
   - 代码评审：沿真实业务入口检查主流程与失败路径、状态边界、是否复用基础设施、测试能否捕获真实回归（指出机械无效单测）。
4. **回报格式**：按“必须修复”与“可选建议”分级，每条写明文件与行号、触发条件、用户影响和预期行为。

## 4. 备用通道（`oil-delegate`）

当 `agy-powertools_external` MCP 不可用，或 `workspace-write` 沙盒限制了合法本地命令（例如访问工作区外受限资源）且已向用户说明时，可使用项目 `.venv/bin/python` 调用 `~/.codex/skills/oil-delegate/scripts/delegate.py` 作为备用通道（需预先完成 `oil-delegate` onboarding）。

## 5. 主 Agent 最终验收

收到 Codex 回报后，主 Agent（Antigravity）必须亲自：
1. 检查 `git diff` / `git status` 确认改动未越界、未弱化测试、未泄露敏感信息；
2. 在里程碑收口或合并前亲自执行完整测试（`make test`）；
3. 按原始用户需求验收业务结果后向用户汇报。
