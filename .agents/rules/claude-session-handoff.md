---
trigger: always_on
---

# 主 Agent 交接与项目进度快照

本项目于 2026-12-01 将主 Agent 由 Claude Code 切换为 **Antigravity**。原 Claude 主会话（`474aa467-a799-449f-935a-e4359764845d`，2026-11-25 至 2026-11-28）的脱敏完整摘录已本地归档于 `var/archive/2026-11-28-claude-session-history.md`（不入 Git，需回查历史细节时可按需检索）。

## 1. 项目里程碑现状（2026-12-02）

| 阶段 | 状态 | 关键依据 / 归档 |
|---|---|---|
| 调研与顶层设计 | 已完成 | `docs/research/2026-11-25-tech-research.md`、`docs/product/PRD.md`、`docs/character/jiang-haiyi.md`、`docs/architecture/overview.md`、`docs/plans/2026-11-26-phase1-plan.md` |
| **M0 地基** | 已完成并合并 | `docs/archive/2026-11-26-M0-foundation.md`、`docs/archive/2026-11-26-M0-rework-clock-provision.md`（注：M0 伴随的 **QQ / LLBot 摸底** 尚待用户备好 QQ 小号后配合扫码） |
| **M1 AI 调用层** | 已完成并合并 | `docs/archive/2026-11-26-M1-llm.md` |
| **M2a 私聊链路** | 已完成并合并 | `docs/archive/2026-11-27-M2a-private-chat.md` |
| **M2b 约定与闹钟** | 已完成并合并 | `docs/archive/2026-11-27-M2b-promises.md` |
| **M2c 说话方式 + 格式补丁** | 已完成并合并 | `docs/archive/2026-11-27-M2c-voice.md`、`docs/archive/2026-11-27-M2c-format.md`（完成盲评 R1、R2） |
| **M2d 说话分寸、多模型定案与时间感知** | **已完成并归档** | `docs/archive/2026-12-02-M2d-manner.md`、`docs/research/2026-11-26-model-api-facts.md` 1.6；完成 R3–v3 全光谱盲评、`[routes.chat]` 定案（主力 `deepseek-v4-pro` + 备用 `mimo-v2.6-flash`）、发言人视角统一与显式时间感知引擎 |
| **轻量群聊思维层验证** | **已完成并合并** | `src/human/mind/group_chat.py`、`src/human/runtime/blind_group.py`、`g01`/`g02` 8 拍剧本；前 3 强 6 条动态群聊链实跑通过（群演 48/48 零中止，用户免评通过），维持 `[routes.chat]` 定案 |
| **M3 她的世界** | **已完成并合并** | `docs/archive/2026-12-02-M3-world.md`；完成 M3a（多角色三层拟人基座与姜海怡零漂移锁定、纯领域引擎）与 M3b（`0006_world.sql`、运行时单写者闹钟/想细/对账/强杀恢复、封闭白名单锚点与拆条跨度归属、三日期建库、0005 升级初始化、`humanctl timeline`）；全量真库 `make test` 1581 passed，非 editable wheel 10+1 passed |
| **M4 记忆** | **当前阶段** | 推进长期记忆存储、向量检索（`bge-m3`）、全路径隐私隔离、聊后提炼与睡前整理；M3 遗留的极端中文复合句语用边界留待 M4+ 语义层统一优化 |
| **M5 关系与情绪 ~ M8 接入 QQ** | 未开始 | M4 完成后顺次推进；完整群聊运行时留 M6–M7，“失联时长→情绪与好感衰减”纳入 M5 持久化设计 |

## 2. 盲评沉淀的“像人 / 去 AI 味”核心判断（用户亲述）

1. **不反复回提旧话题**：普通话题对方没接或已收尾时，不一遍遍追问。
2. **不逐条机械回复、不给自己“加戏”**：直接回应核心意思，不强行汇报“我在干嘛”或过度场景描写。
3. **拒绝过度客气与“心理导师腔”**：不用“随时找我”“别一个人闷着”“xxx 最稳”“问到了吱一声”等套话；情绪反应先于机械确认。
4. **亲疏有度与受冷真实反应**：熟人可换位体谅且适度自然使用日常俗语/脏话（注意对象与收住条件）；热恋对象或铁闺蜜反常长时间不回/敷衍时，情绪随等待时长递进，**心里堵着时情绪优先于日常分享**，且道歉后保留观察期不秒软。
5. **真实时间感与第一视角清醒**：历史记录统一 `我 / 对方`（严禁混用第三人称「她」）并显式标注自然日差与沉默时长，让“几天前闲话翻篇”与“刚被晾了一整天”在模型眼里泾渭分明。

## 3. 私聊聊天路由最终定案（2026-12-02）

- **18 场洁净有效盲评总榜（前 6 强）**：`deepseek-v4-pro` **4.33**（11/18 满分）> `mimo-v2.6-flash` **3.89**（7 满分）> `kimi-k2.7-code` **3.72**（4 满分）> `hy4-flash` / `hy4` / `deepseek-v4.1-flash`（3.50）。
- **已落盘配置（`config/llm.toml`）**：`[routes.chat]` 主力 `deepseek-v4-pro`，备用 `mimo-v2.6-flash`（均 `reasoning_effort = "none"`）；其余非聊天后台路由保持 `deepseek-v4.1-flash`。
- 历史盲评原始材料与用户评分均完整留存于 `var/blind/`（不入 Git）。

## 4. 后续推进路线

1. **启动 M4（记忆）**：调研与设计长期记忆分层、向量嵌入检索（`bge-m3`）、全路径隐私隔离、聊后提炼与睡前整理（并统筹 M3 记入的极端中文复合句语用边界优化）。
2. **穿插 M0 遗留项**：用户备好 QQ 小号后安排 **LLBot 摸底**。
3. **顺次推进 M5（关系与情绪）→ M6（说得像人 & 群聊运行）→ M7（不断片与开关）→ M8（接入 QQ）**。
