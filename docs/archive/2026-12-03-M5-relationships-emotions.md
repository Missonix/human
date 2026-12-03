# M5 任务方案：关系与情绪

- 日期：2026-12-03（v3.1 定稿，已完成验收并归档）
- 状态：已完成并合并（M5a `ab4b7ab` + M5b 本次提交）
- 所属路线：**方向一（开源轻量快速验证版）** — 在保持低成本、强约束与高拟人手感的前提下落地真实可变的关系与情绪机制，并为后续方向二（SaaS 真实生活版）沉淀清晰的关系账本与情绪状态机契约
- 依据：[一期开发计划](../plans/2026-11-26-phase1-plan.md#m5-关系与情绪)、[技术架构 v0.3](../architecture/overview.md#5-关系与情绪)、[PRD v0.6](../product/PRD.md#44-她对你的感情会真实变化)、[人物画像：姜海怡](../character/jiang-haiyi.md)、[M4 归档](./2026-12-03-M4-memory.md)

---

## 1. 目标与边界

M0–M4 完成后，姜海怡具备了多角色三层基座、持续运转的日程/身体/故事线世界，以及基于 PostgreSQL + pgvector + 本地 `bge-m3` 的长期记忆、全路径隐私与承诺/关心生命周期。M5 在此基础上补齐真实演化的社交关系与三维情绪系统：

1. **统一关系卡与可配置数值引擎（`src/human/social/` + `0008_social.sql`）**：用户与 NPC 共用完全同一套关系卡、9 阶段缓冲状态机、固定类别关系信号（严格来源校验 + 统一冒犯裁决 + 按来源去重绝不重复计分）、同类讨好递减、按背叛前上限相对锚定的信任恢复、最多 4 条带受众与期限的情绪印记，以及完整的变更因果审计链；
2. **习惯频率冷落与忙碌豁免（无追扣增量结算）**：按每个联系人历史互动习惯间隔，仅对每日新增且未被忙碌报备覆盖的沉默小时增量结算（每月聊一次的人 3 天不聊扣分为 0；好朋友冷落 7 天扣分 ≥ 熟人的 2 倍；报备考试两周期满后绝不追扣豁免期）；
3. **感情专一硬规则（数据库原子唯一 + 发件前/投递内双闸门 + 有界重想）**：同一时间至多 1 人（含 NPC）处于 `romantic_ambiguous` 或 `dating`，数据库部分唯一索引配合 `character_state FOR UPDATE` 防止并发双占；关系降至 `cold` / `disgusted` / `blocked` 或分手时释放位置；他占位置时对第三方标为暧昧的回复在 `process_thought_done`、`begin_send` 及 `CliSim.send()` 事务内安全取消（不抛未捕获异常退出 `Life`）并触发最多 2 次有界重想（**仅保留感情专一规则，严禁重新添加用户已取消的额外实验护栏**）；
4. **即时冒犯识别与两阶段拉黑（精确绑定送达分条 + 可撤回延迟删好友）**：每条私聊入站同事务登记唯一 `offense_check` 前置作业，优先于该房间思考执行且带超时/失败确定性规则终局兜底；熟人互损判 `banter` 零扣分并统一裁决源；常规恶化进入 `blocked` 必经带 `message_key` 绑定的表达不满回复**确认送达**，仅不亲近对象遇严重辱骂直通拉黑；进入 `blocked` 后全链路封口（含取消已读回执、在途思考与后续入站），渠道删好友走可撤回延迟闹钟；
5. **三维心情与受众安全的主动念头**：心情（开心/低落、放松/烦躁、精力高/低）随身体状态、世界事件、关系信号与昼夜节律动态演化并自然回弹，影响动态 `user` 描述、看手机节奏与**回复消息数量预算**（低落/烦躁/低精力收紧分条数，开心且精力足时更愿意自然多拆几条；跨房间仅传脱敏情绪，不漏私事原因）；主动念头仅消费通过 M4 `is_visible_to` 核验的素材，按实际送达的一轮计日上限与未回衰减，绝不说让人内疚的话；
6. **零回归约束**：不修改已提交迁移 `0001`–`0007`、不修改 `src/human/characters/` 既有 7 份 YAML 原始字节、**姜海怡 `voice.fixed_system_prefix` 跨日逐字节锁定零变动**（所有关系、心情、专一状态与主动念头全部动态注入 `user` 上下文）。

---

## 2. 分阶段拆分策略与门禁

- **M5a（纯领域层与配置契约，commit `ab4b7ab`）**：
  - `src/human/config.py` + `config/runtime.toml` 增补 `[social]` 配置节（全量关系、信号基础分、冷落、信任上限锚点、讨好递减、心情、回复条数预算、冒犯、拉黑延迟与主动念头参数，Pydantic 强校验）；
  - `src/human/social/` 纯领域包：`models.py`、`scoring.py`、`offense.py`、`mood.py`、`proactive.py`、`prompt.py`；
  - 门禁：`make lint && make test-fast` 全绿（1,575 passed），经 `gpt-6.2-astra` 独立首审与复审闭环。
- **M5b（单一迁移 `0008_social.sql` + 持久化 + 原子专一与发件拦截 + 运行时闭环）**：
  - 单一迁移 `src/human/store/migrations/0008_social.sql`（绝不改 `0001`–`0007`，绝不拆二次修补迁移）；
  - 新增 `src/human/core/relationship.py`、`src/human/social/vocabulary.py`、`src/human/store/social.py`、`src/human/runtime/social_jobs.py`；
  - 接入 `src/human/mind/chat.py`（版本化 `m5-chat` 与 `supports_m4` 兼容）、`src/human/runtime/{life,memory_jobs,fake}.py`、`src/human/store/{chat,chat_outbox,memory_evolution,memory_jobs,memory_seed,provision,world,world_commitments}.py`、`src/human/promises/store.py`、`src/human/channels/{base,cli_sim/__init__}.py`、`src/human/world/{director,fast_forward}.py`、`src/human/cli/main.py`（`humanctl relationship show/explain/cancel-unfriend`）；
  - 门禁：`gpt-6.2-astra` 独立评审 `PASS` + 真模型端到端实战检测通过 + 最终全仓真实 PostgreSQL `make test` 全绿。

---

## 3. 核心架构与实现要点摘要

1. **统一关系卡与 M4 投影兼容**：`public.relationships` 统一承载用户与种子/提及 NPC；`0008_social.sql` 幂等回填 `people` 全部存量记录（保留既有 `relationship_tier`，直系亲属/宠物 `eligible_for_romance=false`，前任 `zhou_yi` 初始 `cold` + `trust_ceiling=45`）；`supports_m4` 统一收口 `"m4-chat"` 与 `"m5-chat"`，降级至 `cold/disgusted/blocked` 同步撤销尚未投递的 `care`。
2. **信号词表统一、来源校验与单一冒犯计分口**：`src/human/social/vocabulary.py` 提供聊天与 Digest 共享的 16 类合法信号词表与中文释义，严格排除冒犯与系统日结算；`minor_offense`/`severe_abuse` 仅允许即时 `offense_check` 应用事务计分并经 `public.message_offense_verdicts` 裁决（熟人互损 `banter` 零扣分，跨消息转述须带归因/转述提示交模型复核）；讨好 `praise_flattery` 拆分 7 天滚窗次数与终身累计增量；常规拉黑按来源事件时间晚于 `dissatisfaction_warned_at` 判定。
3. **无追扣增量冷落与多日补结一致**：按独立联系轮次（默认 4 小时）学习 `baseline_contact_hours`（同场连发不破坏月聊低频保护）；重叠忙碌报备默认保留较晚结束时间；跨多日补结按阶段阈值分段推进，确保与逐日结算一致；退出 `cold` 要求道歉后跨日持续正向相处。
4. **感情专一硬规则**：`relationships_one_romantic_partner` 部分唯一索引 + 统一锁序（先锁 `character_state FOR UPDATE`）+ 三段拒发闸门（`process_thought_done`、`begin_send` 事务内安全取消返回 `None`、`CliSim.send()` 投递前事务内 `RomanticExclusivityRejected`）+ `exclusivity_retries <= 2`；到期承诺重想保留原 `promise_id:run_seq` 归属并在耗尽/失败/失效出口原子结算。
5. **即时冒犯调度与两阶段拉黑封口**：`save_inbound` 同事务登记唯一 `social_jobs(kind='offense_check')`；同房思考与同房到期承诺均遵守读水位冒犯门控，他房照常推进，超时/失败落盘确定性规则终局；预警分条绑定 `dissatisfaction_message_key`（≤40 字）仅经 `confirm_sent` 送达写入；进入 `blocked` 原子取消 `planned` `outbox` 与除 `reconcile` 外的 `mailbox`（含 `read_receipt`），保留在途 `sending/unverified` 对账，并排入可撤回延迟删好友闹钟。
6. **三维心情（含回复条数控制）与受众安全主动念头**：`MoodState` 默认带正文原因为 `UNKNOWN_AUDIENCE`，实际渲染的受限印记与心情原因连同受众三元组写入 `restricted_sources` 快照防跨房固化；`mood_glance_multiplier` 接入看手机间隔，`reply_message_budget` + `clamp_reply_messages` 按实际拆条 `MessagePart` 控制条数并完整保留所有 M2/M4/预警受保护键；`social_alarms` 与 `world_progress_at` 解耦；主动首发在 `begin_send` 事务内原子占额（仅计启动当日），`CliSim` 查无投递对账终结释放占额；同房回复与到期承诺按 `thought_seq` 公平合并（普通主动排更低优先级且受同房到期承诺让路）。

---

## 4. 验收与交付记录（2026-12-03）

### 已实测通过
1. **静态检查（`make lint`）**：`ruff check .` 0 告警、`ruff format --check .`（185 文件通过）、`mypy src/human` strict（87 源文件 0 错误）。
2. **全仓测试（`make test`）**：真实 PostgreSQL + 沙盒 `Life` + `SimClock` + 离线向量，**1,991 passed, 0 failed**（`10 deselected` 为 `live` 标记用例，耗时 20m 35s）；收尾后核查本地 PostgreSQL 残留 `human_test_*` 数据库与角色数为 **0**。
3. **独立代码评审（`codex::gpt-6.2-astra` Ultra / `read-only`）**：
   - M5a：首审发现 10 项问题 → 修复并经复审闭环（末 2 处极小边界微调经主 Agent 收口并补单测验证）；
   - M5b：首审发现 6 项高影响阻塞 + 2 项优化 → 全部修复并经聚焦复审签字 **`PASS`**。
4. **真模型端到端实战检测（隔离 `human_test_*` 库，跑完自动销毁，真实 `deepseek-v4-pro` + `deepseek-v4.1-flash` + 本地 `bge-m3`）**：
   - 脚本与报告留存于本地会话 Artifact `scratch/verify_m5_live.py` 与 `verify_m5_live_report.json`（不入 Git）；
   - 18 次真实 API 调用（花费约 ¥0.11），M5 全部新增输出字段与 `[routes.offense_check]` 零校验错误：
     - **正向交流与忙碌报备**：模型准确上报 `busy_notice`（14 天考研豁免至 `2026-12-24`），Digest 自动补记 `remembered_her`（+1 熟悉 / +4 好感 / +2 信任）；
     - **冒犯消歧三连测**：陌生人转述他人辱骂判 `none`（0 误拉黑）、陌生人直接人身威胁判 `severe_abuse` 当场心理拉黑并彻底封口（`deliveries: []` + `+24h` 待删好友）、好友互损毫秒级规则判 `banter` 零扣分；
     - **三维心情对照（含回消息条数与隐私脱敏）**：同一消息下，烦躁低精力态（携带他人私聊私事原因）看手机慢（86s）、仅回 1 条简短回复且零泄露私事；开心高精力态看手机快（56s）、自然回 3 条并融入当天真实日程；
     - **感情专一**：NPC 琪琪占位期间，好友小许表白被自然拉开距离且数据库专一槽位保持唯一；
     - **主动念头与因果追溯**：对方刚报备考研冲刺时主动思考自主选 `seen_no_reply` 标记 `abandoned` 不占额，切入非空闲时段自动 `expired`；`explain_relationship` 按北京时间（`+08:00`）完整还原因果链路。

### 未验证项与已知边界（留待后续里程碑）
- 未执行 10 项 `live` 标记 pytest（按项目约定留待整体验收阶段）。
- 本阶段明确未做项（均按一期计划归属后续里程碑）：
  - NPC 之间互相的关系演化（一期不做）；
  - 完整群聊快筛、群发言额度、错字与 AI 味重写闸门、表情包相册与真模型评测集（留 M6）；
  - 48 小时停机人工理由闸门、备份回退与全链路 `why` 命令（留 M7）；
  - 真实 QQ / LLBot Milky 删好友与改签名协议调用（留 M8）。
