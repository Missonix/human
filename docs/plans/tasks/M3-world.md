# M3 任务方案：她的世界（兼多角色拟人基座）

- 日期：2026-12-02（v4：经 `gpt-6.2-astra` 终审通过）
- 状态：已定稿（可以按 M3a 派发）
- 依据：[一期开发计划](../2026-11-26-phase1-plan.md#m3-她的世界)、[技术架构 v0.3](../../architecture/overview.md#3-生活模拟)、[人物画像：姜海怡](../../character/jiang-haiyi.md)、多角色拟人基座决策（2026-12-02）

---

## 1. 目标与边界

M0–M2 与轻量群聊验证完成后，姜海怡具备了稳定的私/群聊对话、约定履约、第一视角与显式时间感知能力，但她的世界仍是静态的：人设硬编码在 `src/human/persona/provisional.py`，通用去 AI 味规则、姜海怡个人性格与会随时间过期的近况混在一起；缺少流动的身体状态、每日日程、导演与故事线、现实天气与信息流，以及按现实日期建库和时间线核查能力。

**M3 完成后**：
1. 落地**角色无关的三层拟人基座**，角色包放于可随 wheel 安装的 `src/human/characters/`，全链路（建库、`Life`、CLI、私/群聊与盲评引擎）接入 `config.character`；新角色仅需提供角色包即可继承通用去 AI 味底线，且不串入姜海怡个人性格或姓名；
2. 姜海怡的固定系统前缀仅剥离 4 处会随日期过期的语句（迁至当轮动态上下文），其余全部已调优段落与 13 段样例逐字锁死，跨天/跨月保持固定前缀逐字节稳定以命中缓存；
3. 沙盒快进 3 天，从 `origin_at` 起任意时刻恰有唯一活跃块（活动块 5–8 个 + 夜间显式睡眠块），身体、天气、导演配额（上下限与缓冲）、故事线、无锁并发“先想细再回答”、“说过的话算数”（含未来打算与迟到回执纠正）和真实 `SIGKILL` 崩溃重启不丢不重闹钟全部可测通过；
4. 支持按现实日期建库（`2026-12-10`、`2026-12-13`、`2027-02-21` 经真实提问与发送前窄一致性检查验收）、存量 0005 库幂等初始化，以及 `humanctl timeline` 显式区分读库与离线预览。

---

## 2. 分阶段拆分策略与门禁

将 M3 拆分为两个高内聚、前后契约完全锁定、无返工的子阶段：

- **M3a（纯领域层与多角色人设基座，不新增数据库迁移、不改 `Life` 事务循环）**：
  - `src/human/characters/_base/chat_manner.yaml` 与 `src/human/characters/jiang-haiyi/` 完整 YAML 角色包（随 wheel 打包，通过 `importlib.resources` 加载）；
  - `src/human/persona/`（角色加载、强校验、`facts_at` 时刻级事实查询、固定系统前缀与当轮动态近况组装、版本哈希、姜海怡逐字与前缀锁定、画像一致与 26 份盲评脚本防撞题测试）；
  - 全链路从 `config.character` 加载并传递 `CharacterVoice`：`mind/chat.py`、`mind/group_chat.py`、`runtime/life.py`（仅传 `CharacterVoice`，不改事务循环）、`cli/main.py`（解除“姜海怡”署名硬编码）、`store/chat.py`（`Inbound.self_account` 按角色 `slug` 派生）、`store/provision.py`（建库 `display_name`）、`store/chat_outbox.py`（`persona_version`）、`runtime/blind_interactive.py` 与 `runtime/blind_group.py`（引擎支持多角色参数，既有姜专属脚本显式绑定 `jiang-haiyi` 与 `jiang` 别名），配置未知 `config.character` 立即报 `ConfigError`；
  - `src/human/body/`（困、饿、冷、生理期、生病纯状态机）；
  - `src/human/world/` 纯领域与外部适配器：日历、首日起点无缝块与 `[start, end)` 醒来日日程模型、共享校验器与满额容量裁决、导演配额上下限与坏事缓冲（豁免必发生日历/主线里程碑）、5 条故事线状态机、Open-Meteo 天气与 RSSHub 信息流适配器（严格离线隔离）、可序列化重载的 `initial_world_state` + `advance_world` 快进引擎、关键事实窄一致性检查器（如 `cet6_attempts`）。
- **M3b（持久化、运行时闭环、建库快进、存量初始化与 `humanctl timeline`）**：
  - 新增迁移 `src/human/store/migrations/0006_world.sql`（绝不修改 0001–0005）；
  - `src/human/store/world.py`（世界日、日程块、身体、故事线、事件、NPC、时刻生效事实、已确认打算、世界效果幂等表、世界作业表）；
  - 接入 `src/human/runtime/life.py`（基于 `alarms` + `world_effects` + `world_jobs` 的单生命参与者异步调度、无锁并发“想细”与原子恢复、`ChatOutput` 版本化 8 字段与自身锚点、`unverified` 保预留与对账后入档、确定性锚点渲染与迟到回执纠正 `actual_summary`、看手机与当前块/身体统一联动、M7 48h 钩子双挂点、真实子进程 `SIGKILL` 崩溃恢复验证）；
  - 建库快进（`provision.py`）、存量 0005 库幂等初始化（`humanctl world init`）、`humanctl timeline`（读库与 `--preview` 均支持 `--date`）、按 `(route, purpose)` 匹配的 `FakeProvider` 扩展及全部 M3 数据库/场景验收测试。

### 测试与验收门禁
- **开发期局部快速验证**：`make lint && make test-fast`（单元层，秒级）；
- **M3a / M3b 各自合并前门禁**：`make lint && make test`（Ruff check + Ruff format + mypy strict + 单元/数据库/场景三层全量全绿，既有 855+ 用例除明确迁移的 2 条旧单测外零回归）；
- **真实模型表现复核（可选手动）**：自动化测试锁定输入提示词结构、字数与逐句规则覆盖；若需验证真模型表现零退化，在 M3a 后经负责人授权，用同模型（`deepseek-v4-pro`）对抽测脚本跑新旧版对照盲评，仅对实际抽测场景给出行为结论。

---

## 3. 核心架构与详细契约

### 3.1 多角色三层拟人基座与姜海怡零漂移方案

#### 1) 随包目录与统一角色配置
角色包置于 `src/human/characters/`，随 `pyproject.toml` 的 `packages = ["src/human"]` 打包进 wheel，一律通过 `importlib.resources` 读取：
- `src/human/characters/_base/chat_manner.yaml`（**第 1 层 · 通用拟人聊天底线**）：
  - **仅保留跨性格普适底线**：接眼下最在意的事、说完自然停、不硬凑二三条、不顺手留客气口子或催对方汇报、不逐条机械回复、不居高临下做顾问/心理咨询师/家长（禁用心理导师套话）、大白话拒绝书面比喻描写与分析总结腔、没问不主动汇报在干嘛、情绪反应先于机械复述确认、几天前闲话自然翻篇、普通话题问过一次没接不反复追问、**记住近期往来与沉默时长并按亲疏与自身性格真实回应**、诚实与沉浸边界（不知道就认、不现编未发生经历、把文字当真人在说、不跳出角色）。
  - **彻底去个人化**：不写入姜海怡的“嘴硬心软又要面子、受冷不秒软、闺蜜失望少找、恋人没安全感、不爱打句号、杭州话、脏话尺度”。
- `src/human/characters/jiang-haiyi/`（**第 2 层 · 角色专属包**）：
  - `character.yaml`：元数据与**唯一位置来源**（`slug: jiang-haiyi`、`display_name: 姜海怡`、`nickname: 姜姜`、`origin_at: 2026-11-26T00:00:00+08:00`、`birthday: 2004-10-17`、`group_member_aliases: ["jiang"]`、`location: {city: 杭州, latitude: 30.2936, longitude: 119.9912, monthly_fallback_weather: {...}}`）；
  - `persona.yaml`：稳定身份与背景、性格与反面、心理与恋爱观、能力边界、说话方式与脏话尺度、个人分寸补充（含姜海怡专属受冷落/情绪反应强度与恢复节奏）、诚实与特殊口径（微信/照片/学校）、13 段对话样例；
  - `facts.yaml`：时刻级结构化事实初值与转换规则（见 3.2）；
  - `calendar.yaml`：日常作息偏好、有课日固定课表、现实固定事件（含精确时刻，如 `2026-12-12 15:00–17:25` 六级）、常规回家频率规则；
  - `npcs.yaml`、`storylines.yaml`、`slang.yaml`。

#### 2) 姜海怡允许移动的 4 处时变语句与精确前缀门禁
对现行 `src/human/persona/provisional.py`（3,925 字）严格限定**仅移动以下 4 处时变语句**，其余稳定段落与 13 段样例逐字保留：
1. 原第 4 行 `22 岁` → 固定前缀保留 `你生于 2004 年 10 月 17 日`，具体周岁按 `as_of` 写入当轮动态近况；
2. 原第 4 行 `现在是大四上学期` → 移入当轮动态近况（按学期事实自动切换）；
3. 原第 4 行 `你住宿舍，四人间，上床下桌` → 固定前缀写 `你在学校住四人间宿舍，上床下桌`；当前住校内宿舍还是寒假住家里由当轮动态近况给出；
4. 原第 10 行整段（`2026 年 11 月底，你秋招拿了两个 offer... 12 月 12 日第三次考...`）→ 整体迁至当轮动态上下文的“你最近的近况”段，由已提交世界状态的 `facts_at` + 故事线阶段渲染。

**精确前缀与兼容性门禁**：
- **考虑 `service._guided_messages` 动态样例注入**：
  - 同角色、同场景协议、同样例（例如均 0 条到期约定）跨日期（11/26 vs 12/13 vs 2/21）时，provider 实际收到的 `messages[0]["content"]` **全字节相等**；
  - 跨 0 / 1 / 2 条到期约定时，provider 实际收到的 `messages[0]["content"]` 在动态 JSON 样例之前的**固定系统前缀全字节相等**，另单独断言末尾动态 `due_promises` 样例编号随到期列表准确变化；
- **明确迁移两条冲突旧单测并锁定黄金固定人设**：
  - `tests/unit/test_private_chat_turn.py:176`（原要求 `CORE_PERSONA` 含“考过两次六级”及下方要求含“大四”）：将“大四上学期”与“考过两次六级”一起迁为断言 `2026-11-26` 起点动态近况；
  - `tests/unit/test_private_chat_turn.py:341`（原要求 system 以整个 `CORE_PERSONA` 开头）：迁为断言 system 以角色固定系统前缀开头；
  - 新增**黄金固定人设等价测试**：用旧 `provisional.py` 原文仅作上述 4 处批准替换后的预期文本，与角色包拼装出的固定系统人设逐字比对，防止跨日相等却静默漏段；`test_persona_keeps_reply_sections_in_sync_with_portrait` 与 `test_persona_preserves_every_dialogue_example` 继续逐字锁死两段画像与 13 段样例顺序；
- **防撞题口径明确**：
  - 历史行为基线为 **18 场私聊 + 2 场群聊**；
  - 当前自动化防撞题扫描覆盖全部 **26 份脚本（12 静态私聊 + 12 动态私聊 + 2 群聊）**，检查静态台词以及动态脚本的 `cue`、`situation`、`motivation` 等情境字段；字面扫描之外保留架构要求的情境与答法人工核对。

#### 3) 全链路角色解耦与安装态角色 B 验收
- 严格区分三类标识：`character_slug`（配置与角色包目录名）、库内 `character_id`（`UUID`）、群聊 `self_member_id`（默认 `character_slug`，通过 `group_member_aliases` 兼容历史脚本 `jiang`）；
- M3a 接通所有读取/输出角色身份的入口：`config.character` 校验（未知角色立即报 `ConfigError`）→ 启动加载 `CharacterVoice` → 传入 `provision.py`（建库 `display_name`）、`store/chat.py`（`Inbound.self_account` 缺省按角色 `slug` 填充）、`store/chat_outbox.py`（`persona_version` 写角色内容版本哈希）、`runtime/life.py`（`Life._think` 传 `CharacterVoice`，不改事务循环）、`cli/main.py`（终端聊天与状态输出用角色 `display_name`）、`mind/chat.py`、`mind/group_chat.py`、`runtime/blind.py`（静态盲评入口）、`runtime/blind_interactive.py`、`runtime/blind_group.py` 及共享 `runtime/blind_review.html`（公开报告标题与署名支持传入角色 `display_name`；既有姜海怡专属盲评脚本显式校验并绑定 `jiang-haiyi` 与 `jiang` 别名）；
- **测试角色 B 安装态验收**：使用测试角色 B（`lin-su`，南京人、温和克制、容易和解、使用标点、不讲脏话），通过构建出的**非 editable wheel** 安装到独立临时环境（不挂载源码根目录）启动独立进程，仅凭 B 的配置验证：建库姓名、假 provider 实际收到的私聊请求、CLI 署名、静态/群聊盲评报告署名与 `@自己`/`@他人` 校验、南京默认天气，以及同一“朋友失约/迟回”情境下提示词只含通用基座与 B 的温和性格，绝不出现“姜海怡”或姜的嘴硬/不秒软/脏话措辞。

---

### 3.2 时刻级结构化事实契约（`facts_at`）与窄一致性检查

1. **精确到时刻且区分主体与历史来源**：
   - `FactEntry(subject, fact_key, value_type, value, statement, effective_from, effective_until, source_event_key)`，采用北京时间半开时刻区间 `[effective_from, effective_until)`，同一 `(subject, fact_key)` 在任意时刻至多 1 条有效记录；
   - **唯一接口签名**：
     - `facts_at(history, as_of: datetime, *, subject: str) -> Mapping[str, FactEntry]`（按指定主体返回，避免 `self` 与 NPC 同名 `residence` 覆盖）；
     - `all_facts_at(history, as_of: datetime) -> Mapping[tuple[str, str], FactEntry]`（返回 `(subject, fact_key)` 复合键全表）；
   - **明确来源边界与 M3a → M3b 过渡约定**：
     - 角色包 YAML 只提供初值与转换规则（供初始状态构建）；
     - **M3a 过渡期（单独合并到 0005 库、世界表尚未持久化前）**：`build_chat_prompt` / `build_group_prompt` 接收可选的 `world_context` / `WorldState` 快照，单测可直接注入任意时刻的 `WorldState` 渲染动态近况；0005 库上运行的 `Life._think` 暂以角色包 `initial_world_state` 在 `origin_at` 的起点近况作为过渡默认（保证单独合并 M3a 后 0005 库聊天不丢近况且与 M2 行为等价）；
     - **M3b 落盘后（正式切换）**：`Life._think`、窄一致性检查与读库 `timeline` 全面切换到只读数据库已提交的世界状态与 `character_facts`（反映实际选中的 offer 分支与事件），过渡默认路径仅保留给纯无库单测/静态场景；离线 `timeline --preview` 读取同一种子推进后的模拟世界状态；
   - **关键时刻对齐**：
     - `2026-12-12` 六级：`14:59` 为 `cet6_attempts=2, cet6_status="not_taken"`；`[15:00, 17:25)` 为 `cet6_attempts=2, cet6_status="in_exam"`；`17:25` 起为 `cet6_attempts=3, cet6_status="awaiting_result"`（`source_event_key="storyline:cet6:exam_completed"`）；
     - `2027-02-21` 返校：`semester="大四下学期"`、`residence="dorm"`、`winter_home` 阶段 `"returned_to_campus"` 均于 **`2027-02-21T00:00:00+08:00`** 生效（与纯日期 `2027-02-21` 按 `08:00:00+08:00` 建库验收完全对齐）。
2. **M3 关键事实窄一致性检查器**：
   - `check_key_facts(text: str, self_facts: Mapping[str, FactEntry]) -> list[FactViolation]`：首批覆盖结构化关键事实（`cet6_attempts` 与 `semester`），接入思考结果核对与发送前检查（被拦时触发重试/兜底并记录事件）；
   - 三库真提问验收明确：同一动态假模型按**实际收到的当轮动态事实**生成回答，验证模拟渠道收到 12/10（两次未考）、12/13（三次等成绩）、2/21（已返校大四下）及 5 条故事线对齐；同时另注入同一句固定待发消息“我已经考过三次六级了”验证 12/10 拦截、12/13 放行。完整记忆一致性仍归 M4。

---

### 3.3 身体状态模型（`src/human/body/`）

纯函数推进，时间一律走 `human.core.clock`：
- **困（`fatigue` 0–100 + `sleep_debt_minutes`）**：熬夜（晚于正常入睡或睡眠 < 6.5 小时）累积睡眠债务，推迟次日非硬性早课/考试日的起床时刻（45–120 分钟），提高白天困倦度；
- **饿（`hunger` 0–100 + `last_meal_at`）**：随距上顿饭时长增长，完成含餐日程块后重置；
- **冷（`cold` 0–100）**：结合角色体质与当日天气温度/降水/室内外状态计算；
- **生理期（`period_cycle_days=30` + `last_period_start_date`）**：第 1–2 天 `period_pain="high"`，拉低精力、日程偏向宿舍休整、拉长看手机间隔；
- **生病（`illness`: `None | IllnessState(kind, started_at, expected_end_at, severity)`）**：导演可选事件触发，持续 2–4 天，到期自动恢复；
- **输出**：`describe_body(state, now)` 供排日程与当轮聊天提示词，数值修正系数供看手机模型与起床计算。

---

### 3.4 首日无缝覆盖、“一天”边界、容量裁决与看手机单一真相源

1. **从 `origin_at` 起任意时刻恰有唯一活跃块**：
   - `initial_world_state` 在角色 `origin_at`（`2026-11-26T00:00:00+08:00`）即生成起点前夜截断块（如 `[00:00, 01:30)` 夜间休整 + `[01:30, 08:00)` 显式 `sleep` 块，并在 `08:00` 登记首个 `plan_day(2026-11-26)` 唤醒闹钟；若某角色 `origin_at` 已处于睡眠窗口内则直接生成截断睡眠块 `[origin_at, first_wake_at)`），彻底杜绝首日 `00:30`/`02:30` 无块退回旧课表；
2. **醒来日（`wake_date`）+ 半开时刻区间 `[start_at, end_at)`**：
   - 每次起床（`effect_key="plan_day:{wake_date}"` 唯一保护，一次起床只排一次）排出：`[wake_at, sleep_at)` 内的 **5–8 个活动块**（允许 `sleep_at` 跨过次日午夜如 `01:30` 或 `02:30`）+ 末尾 1 个显式 `sleep` 块 `[sleep_at, next_wake_at)`；
   - 运行时一律按 `start_at <= now < end_at` 查当前块，绝不按 `now.date()` 查日；`sleep` 块结束时刻 `next_wake_at` 直接登记为次日唯一 `plan_day` 闹钟；
3. **满额容量与约束冲突裁决（模型排班与保底模板共用校验器）**：
   - 优先级：**必发生硬事件（考试/必上课） > 先确认的未来打算 > 身体限制 > 常规活动块**；
   - 常规活动块通过合并相邻同类型块维持 5–8 个活动块；
   - 若硬事件 + 已确认打算超出 8 块容量或时段互斥：后确认的打算自动移至同日不冲突时段，若仍放不下则顺延次日或标记 `deferred` 并记事件留痕（绝不静默丢失或让保底模板失败）；
   - 若某极端日固定硬事件排布本身导致无法压进 8 块（例如 4 个互不相邻且不贴起床/入睡边界的硬块，至少需 4 个硬块 + 5 个非零间隙块 = 9 块），校验器按“保留全部必发生硬块并连续覆盖 `[wake_at, sleep_at)` 所需的最小块数” `min_required_blocks = len(fixed_blocks) + non_empty_gap_count` 将当日活动块上限放宽至 `max(8, min_required_blocks)`，确保必发生硬事件永不被删且保底排班恒有合法解；
4. **看手机与聊天状态单一真相源**：
   - `save_inbound`、`change_mode`（解除暂停重排）、`read_inbound` 与当轮聊天提示全部读取当前 `[start_at, end_at)` 活跃块（`phone_availability`：`unavailable / brief / normal / free`）与 `body_states` 修正；`unavailable`（如睡觉或 12/12 六级考试中）将下次看手机推迟至该块结束后。

---

### 3.5 无锁并发“想细”与 `world_jobs` 单一状态机（M3b）

- **全局作业表 `world_jobs` 为单一状态机真相源**（私聊 `mailbox` 强制要求真实 `conversation_id`，全局世界作业由 `world_jobs` 独立承载，状态流转：`queued → running → done → applied`）：
  - `Life._step()` 准备启动某私聊思考时，在短事务内查当前活跃块：
    - 若 `can_elaborate=true` 且 `detail_status == 'none'`：在同一事务内将块标为 `detail_status='pending'`，插入唯一 `world_jobs(kind='elaborate_block', dedupe_key=f'elaborate:{block_id}', status='running')`，将等待该块的私聊思考标为 `status='waiting_world', waiting_job_id=job_id`（`next_work` 跳过 `waiting_world`，避免反复选中），提交后由 `Life` 用 `clock.spawn` 调共享 `LLM` 的 `[routes.life_detail]`；
    - 若已有同块 `pending`：直接将新来的私聊思考标为 `waiting_world` 共享同一 `job_id`，不重复派活；
  - 后台 `life_detail` 仅将结果（或失败标记）通过独立短事务持久化到 `world_jobs(status='done', result=...)` 后调用 `self.wake()`；
  - `Life._step()` 优先扫描 `world_jobs(status='done')`（兼兜底漏唤醒通知）：在单短事务内写唯一 `schedule_blocks.detail_text`（失败则写确定性兜底句）、置 `detail_status='ready'`、标 `world_jobs.status='applied'`、将全部 `waiting_job_id=job_id` 的思考恢复为 `queued`；若时间已跨入下一块，原细节仍归档给原块，恢复后的思考按当前新活跃块重判；
  - **崩溃原子恢复**：`_recover()` 将 `world_jobs(status='running')` 重置为 `queued`（保持 `detail_status='pending'`，不重复建 job，由 `Life` 重新派发执行），已 `status='done'` 未 `applied` 的 job 直接进入 `_step()` 补应用；`paused` 模式下不新派发想细。

---

### 3.6 “说过的话算数”：`future_plans` 与结构化自身锚点（M3b）

#### 1) 未来打算（`future_plans`）版本化协议与预留语义
- `ChatOutput` 新增可选字段 `future_plans: list[FuturePlanDraft] = Field(default_factory=list)`（默认空列表，兼容历史 7 字段 `decision_records` 与旧假模型输出）；升级 `_CHAT_OUTPUT_INSTRUCTIONS` 明确列出 8 个字段、`prompt_version="m3b-chat"`，更新普通和到期约定两种样例；
- `FuturePlanDraft(message_key, when_text, plan_text, location_hint)` 必须绑定到 `messages` 中真实存在且**长度 ≤ 40 字**的那一条（防止 `split_messages` 拆条错绑），且 `when_text` 能经 `human.promises.dates.resolve` 解析为明确未来日期；
- **严格发件箱预留语义**：
  - 写入 `reservations(kind='plan', status='reserved')`；
  - **仅当绑定 `outbox` 明确 `cancelled` 或 `failed` 时释放预留**；
  - **`unverified` 必须保持预留**，直到唯一回执或事后对账确认（`confirm_sent`）时，按**绑定消息实际送达时刻 `sent_world_time`** 与保存的 `PromiseDateRules` 换算目标日期（覆盖跨午夜对账），经 `planned_intentions.source_reservation_id` 唯一约束幂等入档一次；
  - 若目标日日程已排好，增量重排目标日尚未开始的可移动块以纳入该打算。

#### 2) 自身锚点来源、确定性渲染与迟到回执纠正
- **双通道自身锚点抽取（从实际发送产生，不依赖空 `new_details`）**：
  - 扩展 `NewDetail` 增加可选字段 `state_kind: Literal["location", "activity"] | None = None`、`state_value: str | None = None`（兼容原有 2 字段格式）；
  - 同时在发送确认/预留入口配备轻量确定性规则抽取器：扫描实际送达（≤ 40 字）的出站消息文本中明确的当下自身地点自述（如“我在图书馆 / 刚到食堂 / 在宿舍 / 回家了”），若模型 `new_details` 未标注则自动补生成自身锚点，并校验元数据与所绑原话一致；**锚点仅记录角色自身状态，严禁收入对方私聊内容**；
  - 同一日程块允许按 `sent_world_time` 顺序记录多条自身锚点（支持同块先后换地点，如 14:00 在图书馆 → 15:00 回宿舍）；
- **确定性核心渲染（彻底不依赖自由文本矛盾识别）**：
  - 块结束调用 `[routes.life_detail]` 返回 `BlockActualSummary(actual_location, actual_activity, summary)`；
  - 若该块不存在已确认的自身锁定锚点，可直接使用模型摘要（失败则用块信息兜底）；
  - **只要该块存在任意已确认的自身锁定锚点，`actual_summary` 严格仅由代码基于已核验的锁定锚点时间线与已校验结构化字段确定性渲染**（如 `14:00 在图书馆` 或 `14:00 在图书馆，15:00 回宿舍`），不再把未经结构化核验的模型自由摘要直接拼入，从结构上杜绝“结构化地点填对了、自由摘要仍胡写‘在宿舍睡觉’”；
- **迟到回执回溯纠正**：若 14:00 消息在 15:30 块结束时尚为 `unverified`，16:00 对账确认后，按实际送达时刻定位回原日程块，补录自身锚点并幂等重算该块 `actual_summary`。

---

### 3.7 导演上下限节奏、必发生事件解耦与 5 条故事线

- **两类事件彻底解耦**：
  - **必发生事件（`calendar` / `storyline_milestone`）**：12/12 15:00–17:25 六级、12/19–20 小雨考研、1/4–15 期末周、1/18 寒假回家、2/5–6 除夕春节、2/21 返校、5 条故事线必经节点——**永不占用导演配额，永不受冷静缓冲阻塞**，以 `effect_key` 去重；
  - **导演可选事件（`director`：`minor / medium / major`）**：
    - `minor`（小事）：每天 1–3 件；
    - `medium`（中事）：滚动 7 天窗口**上限 2 件 + 保底下限 1 件**（若连续 6 天未发生任何导演 `medium`，第 7 天必触发 1 件；若第 7 天恰处于负面中/大事的 24h/72h 冷静缓冲期，则当天必触发 1 件**中性或正面（`neutral / positive`）**导演中事——从而同时 100% 满足“滚动 7 天 1–2 件中事”与“冷静缓冲期零负面中/大事”，两者绝不冲突）；
    - `major`（大事）：滚动 30 天窗口上限 1 件；
    - **坏事冷静缓冲**：发生 `negative` 导演中事后 24 小时、大事后 72 小时禁止再触发 `negative` 导演中/大事。

---

### 3.8 可序列化重载的快进引擎与连续水位（对接 M7）

M3a `src/human/world/fast_forward.py` 提供两个纯函数入口：
1. `initial_world_state(pack, *, world_seed: int, rules_version: str) -> WorldState`：生成含首日前夜/睡眠截断块、初始身体/故事线/NPC/事实与首个 `plan_day` 闹钟的完整可序列化 `WorldState`；
2. `advance_world(state: WorldState, target_time: datetime, *, weather_for_day=..., planned_intentions=...) -> AdvanceResult`：
   - 接收已提交状态（含 `world_seed`、`rules_version`、`data_version`、已决故事分支、已确认打算与实际块），幂等推进至 `target_time`；
   - **可重载的确定性随机与版本**：`world_seed` 统一为 `1 .. 2**63 - 1` 的正 `bigint`；建库时若 `config.random.seed` 非空则确定性映射到该范围，若为 `None`（包含 SIM 未设 seed 与 REAL）则在建库时生成一次并持久化到 `character_state.world_seed`；同时持久化 `world_rules_version` 与 `world_data_version`（版本不匹配时不静默覆写历史，显式记录）；每项随机选择由 `blake2b(f"{world_seed}:{rules_version}:{effect_key}")` 派生；
   - **连续水位定义**：`world_progress_at` 定义为“此前所有到期世界闹钟均已最终落盘提交（不存在早于它的未完成 `pending` 闹钟或 `queued/running/done` 世界作业）的连续水位”；早一块总结未完成时，晚一块完成不得越过早一块时刻推进 `world_progress_at`，重启后按 `world_effects` 与 `world_jobs` 幂等补齐；
   - **M7 48h 钩子双挂点**：`check_world_gap(world_progress_at, now)` 同时挂在 `Life._recover()`（重启恢复）与 `Life._loop()`（进程未重启但检测到系统睡眠唤醒时间跳变）两处，M3 直接放行推进，M7 无缝接入 >48h 人工理由闸门。

---

### 3.9 持久化（`0006_world.sql`）与新建 / 存量升级 / 预览三条路径（M3b）

1. **数据库表（`0006_world.sql`，不改 0001–0005）**：
   - `character_state` 新增 `world_seed bigint NOT NULL DEFAULT 1`、`world_rules_version text NOT NULL DEFAULT 'm3-v1'`、`world_data_version text NOT NULL DEFAULT ''`、`world_progress_at timestamptz`；`alarms` 新增可空列 `cancelled_world_time timestamptz`（取消闹钟时写入当时世界时刻，供 `timeline --date` 精确回溯任意历史截点的待执行闹钟）；
   - `reservations.kind` 扩展允许 `'plan'`、`'self_anchor'`；`thoughts` 新增 `waiting_job_id uuid` 并允许 `status = 'waiting_world'`；
   - 新增表：`world_days`、`schedule_blocks`、`body_states`、`world_storylines`、`world_events`（唯一 `effect_key`）、`world_npcs`、`character_facts`、`planned_intentions`、`world_effects(character_id, effect_key)`、`world_jobs(job_id, kind, dedupe_key, status, payload, result)`；
   - 同刻优先级：`block_end` → `plan_day` / `block_start` → `director` / `browse` → `read` / `thought` / `outbox`；`paused` 模式下暂停新世界闹钟与想细。
2. **新建库（`provision.py` / `humanctl db create [--as-of ...]`）**：
   - 先捕获单一 `target_time`（`--as-of` 仅限 `SANDBOX/SIM`，纯日期如 `2026-12-13` 解析为当日 `08:00:00+08:00`；`REHEARSAL/PRODUCTION` 始终对齐真实时钟；早于 `origin_at` 报错）；
   - **SIM 建库 `--as-of` 与 `start_runtime` 时钟起点明确规则**：`create_database(..., as_of=...)` 将 `as_of` 写入 `character_state.life_progress_at` 与 `world_progress_at`；`start_runtime` 启动已有 SIM 库时，**默认以库内持久化进度 `progress` 作为 `SimClock` 起点**（`config.clock.start` 仅用于新建库且未传 `--as-of` 时的默认创建起点，不再在启动阶段用 `max(config.clock.start, progress)` 悄悄把历史建库往前跳走）；只有调用方显式传入 `start_at` 覆盖参数且不早于 `progress` 时，才从该显式时刻启动；
   - 离线用 `initial_world_state` + `advance_world` 算好世界种子（零外网、零 `LLM.open`），在 `__creating` 临时库 owner 连接单事务内原子写入 `instance_identity`、`characters`（用角色包 `display_name`）、`character_state`（默认 `paused`）、世界表与首个闹钟，然后断开改名发布；
   - 起点同日建库不刷额外 `domain_events`（保持 `test_environment.py:120` 1 条 `system.db_created` 断言成立），`for_test=True` 走同一初始化路径，保留 `test_provision.py` 与 `test_startup_roles.py` 既有保护。
3. **存量 0005 库升级**：
   - `humanctl db migrate` 仅执行 `0006_world.sql` 与迁移事件；
   - 新增 `humanctl world init --config ...`：按库内现有 `life_progress_at` 幂等补种空白世界表与首个闹钟，并扫描存量已确认 `outbound` 消息与 `self_facts` 将对应自身锚点约束到补出的历史块中，完整保留旧消息、模式与承诺。
4. **时间线核查（`humanctl timeline` 统一 `--date` 语义）**：
   - **读库模式**（`humanctl timeline --config <toml> [--date <YYYY-MM-DD|ISO>]`）：严格只读数据库，连库/读库失败直接报错绝不伪造重算；传 `--date` 时按该历史截点回溯展示当时生效事实、当时故事线节点与当时待执行闹钟；
   - **离线预览模式**（`humanctl timeline --preview --date <YYYY-MM-DD|ISO> [--character <slug>] [--seed <int>]`）：纯离线推进展示；
   - 两种模式同屏输出：模式标记（库内记录/离线预览）、角色、北京时间截点、最新生效关键事实及 `source_event_key`、5 条故事线当前节点、每日日程/事件摘要、下一个 `pending` 闹钟。

---

### 3.10 外部感知（Open-Meteo & RSSHub）离线防线与按 `(route, purpose)` 假模型

- **离线防线**：同时识别 `isinstance(clock, SimClock)` 与 `config.clock.mode == ClockMode.SIM`，叠加建库快进、离线 `timeline --preview` 与非 `live` 测试，上述场景严禁创建真实 HTTP Provider；真实 Provider 由 `Life` 创建并在关闭时 `close()`，位置坐标与月度降级天气全部来自当前角色 `character.yaml`；真实 HTTP 在数据库事务外执行，带 `httpx` 超时 + `clock.timeout_at` 总截止，RSS 流式限 1MB、拒 `<!ENTITY`、剥离外链，等待与取消一律走 `Clock`；
- **按 `(route, purpose)` 匹配假模型**：在 `llm.provider.Request` 增加本地元数据 `route: str | None = None`、`purpose: str | None = None`（不发往 OpenDesign 远端，仅本地记账与 `FakeProvider` 匹配用，区分 `chat` / `schedule` / `elaborate_block` / `block_summary` / `browse`），确保并发乱序下各路径精准匹配各自假响应，不吃聊天队列，也不靠保底模板假绿。

---

## 4. 验收清单

### M3a 验收（合并门禁：`make lint && make test`）
1. **多角色基座与姜海怡零漂移**：
   - 随包加载 `jiang-haiyi` 与 `_base/chat_manner.yaml`；用旧 `provisional.py` 仅作 4 处批准替换后的黄金文本校验实际固定系统人设逐字一致；跨日（11/26、12/13、2/21）验证同样例下 provider 实收 `messages[0]["content"]` 全字节相等，跨 0/1/2 条到期约定时固定前缀全字节相等且动态编号正确；画像同步与 13 段样例逐字全绿；26 份盲评脚本防撞题（含动态情境字段）通过；
   - 通过非 editable wheel 安装到独立临时环境（不挂载源码根目录）仅凭测试角色 B（南京温和性格）配置启动独立进程，验证建库姓名、假 provider 实收私聊请求、CLI 署名、静态/群聊盲评报告署名与 `@自己/@他人` 校验、南京默认天气与同失约情境下零姜海怡措辞混入；未知 `config.character` 报错；
2. **时刻级事实与窄一致性检查**：
   - `facts_at(..., subject="self")` 与 `all_facts_at` 精确验 12/12 `14:59` / `16:00` / `17:25` 与 2/21 `00:00` 返校生效，且不同 `subject` 同键不覆盖；
   - `check_key_facts` 对“我已经考过三次六级了”在 12/10 拦截、12/13 放行；
3. **纯领域引擎与离线防线**：
   - 首日 `00:00`/`00:30`/`02:30`、普通跨午夜熬夜、延迟起床、生理期前两天低精力、硬事件超限与冲突打算 `deferred` 排班校验全过；
   - 导演滚动 7 天上下限（1–2 件）、30 天上限（≤ 1 件）、坏事后 24h/72h 缓冲、及“12 月上旬发生导演大事后 12/12 六级仍必发生”；
   - `WorldState` 序列化丢弃原对象重载后续推，与一次性推进、跨午夜分段推进三者的**完整 `WorldState`**（含身体、全部事实、故事线、日程块、已确认打算、事件列表、连续水位 `world_progress_at` 与下一闹钟）100% 一致；
   - Open-Meteo / RSSHub 正常样本、超时、关闭、损坏、>1MB、实体注入及真实出网即报错防线全过。

### M3b 验收（沙盒库 + 按 `(route, purpose)` 假模型 + `SimClock`，合并门禁：`make lint && make test`）
1. **快进 3 天**：每日起床、5–8 活动块+夜间睡眠块连贯，事件档次符合导演节奏、坏事有缓冲；00:30/02:30/延迟起床/生理期前两天/12/12 15:30 考试中来信不提前看手机均验证；确认排程确实来自模型响应、天气进入身体/日程、RSS 样本反应进入后续聊天输入；
2. **日期正确**：12/12 排入六级块，1/18 后住家里；
3. **无锁并发“先想细再回答”**：挂起 `life_detail`，两房间同时问“在干嘛”且另一到期 `outbox` 照常发出，两房间共享同一份落盘 `detail_text`，跨块不串用；
4. **说过的话算数**：
   - `future_plans` 完整 6 条路径（旧 7 字段兼容、错 key/超 40 字拒收、取消释放、`unverified` 保预留+跨午夜对账入档、重复回执幂等、目标日排班纳入“周六回家”）；
   - `actual_summary` 从真实发送出发（不预插锚点），覆盖同块先后换地点、16:00 迟到回执纠正，以及“结构化地点正确但模型自由摘要胡写‘在宿舍睡觉’”仍输出确定性锚点渲染且无对方私事；
5. **崩溃不丢不重闹钟（真实子进程 `SIGKILL`）**：在领取后、提交前、提交后通知前分别强杀 `Life` 重启，核验效果恰好一次、后继闹钟不丢不重、连续水位不错跳、挂起排程模型时不阻塞到期 `outbox`；
6. **三个独立测试库真提问 + 发送前校验 + 存量升级 + `timeline`**：
   - 分别按 `2026-12-10`、`2026-12-13`、`2027-02-21` 建库并实际启动提问，同一动态假模型据实际收到的动态事实答题，验模拟渠道收到回复与 5 条故事线对齐；再注入固定“我已经考过三次六级了”验 12/10 拦 / 12/13 放行；
   - 存量 0005 库执行 `db migrate` + `humanctl world init` 幂等保留旧数据并约束已有确认事实；
   - `humanctl timeline` 验证读库模式（含 `--date` 历史截点回溯与连库失败直接报错）和 `--preview --date` 模式同屏输出全部核查依据。

---

## 5. 本阶段明确不做

- 完整记忆检索、向量嵌入（bge-m3）、全路径隐私隔离与聊后提炼/睡前整理（留 M4）；
- 完整关系卡数值演化、失联好感衰减与感情专一状态机（留 M5）；
- NPC 独立自治日程、真实网页浏览/搜索、表情包与完整群聊运行（留 M6）；
- 48 小时人工理由闸门与备份回退完整运维命令（留 M7，但 M3b 已提供可续算 `advance_world` 与双挂点 `check_world_gap`）。
