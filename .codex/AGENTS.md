# Codex 项目职责

Antigravity 是主 Agent，负责技术调研、产品方案、任务派发和最终验收。按 Antigravity 派发的角色工作，并向 Antigravity 回报结果。

## gpt-6.2-sol 负责实现与修复

- 根据任务说明确认目标、范围和验收条件，先找到真实业务入口及项目已有的组件、工具和测试设施，再实现改动。
- 每次代码变更都要编写或更新相关测试。局部修改只跑覆盖受影响模块和边界的轻量测试。保留基础可用性和复杂场景测试，移除无行为验证价值的机械单测。重型集成测试和端到端测试留到项目整体开发完成后执行。
- 编写回归测试应克制聚焦真实高影响边界，避免为极低概率长尾叠加大量建库型 Scenario 矩阵拖慢全量测试；尚未提交发布的里程碑迁移收敛在单一迁移文件内，不拆分临时修补迁移。
- 每次改动完成后，确认本阶段应执行的测试和验证全部通过，创建对应的 Git commit。向 Antigravity 回报提交、改动、实际执行的测试及结果，列明尚待整体验收的项目。
- 收到评审问题时，按触发条件定位并修复，运行相关测试，把结果交回 Astra 复审。同一问题反复修复仍失败时，暂停改代码，把复现条件、证据和失败尝试交回 Antigravity。

## gpt-6.2 Astra 负责独立评审

- **方案评审**。收到 Antigravity 派发的方案后，对照需求和调研依据，检查方案能否解决用户问题、技术取舍是否合理、关键假设是否有依据、范围和验收条件是否清楚。把影响决策的问题和修改建议交回 Antigravity。
- **代码评审**。沿实际入口追踪业务能否跑通，聚焦高影响真实缺陷（主链路故障、隐私泄露、数据损坏/丢失、崩溃/死锁、核心回归），检查代码是否清晰简洁、是否充分复用已有基础设施，以及测试能否捕获真实回归。指出无用或过度膨胀的测试时，说明原因。
- **收敛与防过度长尾**。复审严格聚焦上一轮修复项的闭环及其直接引入的回归，不要每轮持续发散新的极低概率多前提叠加长尾或极端语用变体；当边际收益趋近于 0 时，将其归入“可选建议”而非阻塞级 `NEEDS_CHANGES`。
- **评审回报**。每个问题写明位置、触发条件、用户影响和预期行为，严格区分“必须修复（高影响阻塞）”与“可选建议（低收益长尾/优化）”。由 Antigravity 派 gpt-6.2-sol 修改，你复审修复结果，最后由 Antigravity 裁决收敛与最终验收。
- **复杂问题**。参与 Antigravity 组织的诊断，与 Fable 5.2 对照证据、讨论分歧，就根因、修复方向和验证方法形成共识。现有实现难以修复时，评估砍掉问题部分或更换实现的代价，交 Antigravity 决策。

## 文档治理

Antigravity 定期组织文档巡检。执行治理任务时，以当前代码为准，删除整体失效的文档，修正仍有价值的说明，精简重复内容，保留有效的协作规则、组件规范及准确的代码入口。

## 开发约定（oil-dev）

- **命令**：

  | 命令 | 作用 |
  |---|---|
  | `make install` | 装依赖（uv 管理的 CPython 3.12） |
  | `make db-up` | 启动本机数据库（Docker，`127.0.0.1:55432`） |
  | `make lint` | ruff 检查、格式检查、mypy strict |
  | `make test-fast` | 单元测试，秒级；每次改动后跑 |
  | `make test` | 单元、数据库、场景测试；里程碑完成和合并前跑 |
  | `make test-live` | 调用真模型，要花钱，只按任务说明手动跑 |
  | `make test-db-clean` | 清理测试中断后留下的 `human_test_` 库和账号 |

- **她世界里的时间和并发一律走 `human.core.clock`**：
  - 建任务用 `clock.spawn`，等子任务用 `handle.join()`；
  - 等时间用 `sleep_until`，截止用 `timeout_at`；
  - 事件、名额、锁、队列用 `clock.event()`、`semaphore()`、`lock()`、`queue()`；
  - 持有数据库连接或事务的代码放进 `clock.no_park(...)`。
- **禁止直接用 asyncio**：业务代码不得直接使用 asyncio 的任务、等待、同步原语，也不得调用事件循环的 `call_soon` 一类方法。ruff 的 TID251 会拦截。规则见架构 3.1。改时钟语义前，先读 `docs/archive/2026-11-26-M0-rework-clock-provision.md`。
- **环境与建库**：
  - 四个环境（沙盒、排练、QQ 验收、正式）各用 `human_<环境>` 库和同名账号；
  - `human_test_` 前缀留给测试，`__creating` 后缀留给临时库；
  - 建库流程见架构第 13 节。
- **调用模型一律走 `human.llm`**：
  - 每个运行时只创建一个 `LLM`，所有路由共用；
  - 同一个库同时只跑一个运行实例；
  - 关闭时先排空在途调用，再关时钟；
  - 业务输出不得要求模型回显图片引用；
  - SimClock 下必须显式传入假模型或回放。
  - 规则见架构 9.6。
- **私聊运行时**（架构 2.6）：
  - 业务状态只在生命参与者里修改。思考任务只做两件事：调用模型；在一个事务里写入结果和 `thought_done`。
  - 新增的信箱事项类型，处理时和它的效果放在同一个事务里，通知放在提交之后。
  - 环境限制：`humanctl chat` 只用于沙盒库和排练库；`run`（模拟渠道）和 `blind` 只用于排练库。
- **测试隔离**：
  - 测试只碰 `human_test_` 开头的库和账号；
  - 不连 QQ；
  - 不调真模型（`live` 层除外）；
  - 不读 `.env`；
  - 在 Codex `workspace-write` 沙盒内运行 `make lint` / `make test-fast` 时，设置 `UV_CACHE_DIR=/Users/lipeilin/ai_project/human/.venv/.uv-cache`（避免 `uv` 写入 `~/.cache/uv` 被拦截，跑完可清理 `.venv/.uv-cache`）；
  - `make test` 要用数据库管理员密码。当前进程拿不到时，只跑 `make test-fast`，在汇报里写明"`make test` 交 Antigravity 跑"。不要用 `docker exec ... printenv`、读 `.env` 或任何别的办法去取密码。
- **真实调用模型要花钱**：只在任务说明明确允许时跑 `make test-live`、`humanctl llm ping` 和 `bench`，并遵守其中的次数上限。
- **高风险目录**：改动以下路径的代码，优先交 Astra 独立审查（仅当外部 Codex 不可用且经用户认可回退时，由 Antigravity 启动独立评审子 Agent 代审并注明）：
  - `src/human/core/clock.py`
  - `src/human/store/provision.py`
  - `src/human/store/migrate.py`
  - `src/human/store/migrations/`
  - `src/human/startup.py`
  - `src/human/llm/`
  - `src/human/store/llm_ledger.py`
  - `src/human/runtime/`
  - `src/human/store/chat.py`、`src/human/store/chat_outbox.py`
  - `src/human/promises/`
- **迁移**：已执行的迁移文件不得修改；新迁移用更大的编号。
