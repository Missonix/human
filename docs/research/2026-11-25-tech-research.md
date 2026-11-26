# 拟人角色项目：框架与技术栈调研报告

- 日期：2026-11-25
- 范围：一期只做 QQ 渠道，优先做好"活人感"和角色的真实生活两项核心能力，同时为长期迭代留出扩展空间
- 方法：分四个方向并行调研（拟人/陪伴框架、记忆系统、QQ 接入、运行时与技术栈），结论经过交叉核对
- **后续决定（2026-11-26）**：一期不用 Claude 模型，开发阶段用 deepseek-v4-flash 和 GLM 系列对比。另外，NapCat 已删库，QQ 接入以第 3 节为准。下文中的模型推荐仅作历史参考，以[技术架构](../architecture/overview.md)第 9 节为准。
- 可信度说明：调研期间 WebSearch 不可用。数据来自直接抓取的 GitHub 页面、官方文档和 GitHub 镜像 API（ungh.cc）。**中文社区（B 站、知乎、QQ 群）的口碑没有覆盖到**，这是最大的信息缺口。标【未核实】的内容需要后续验证。所有基准分数都是厂商自报。

---

## 0. 总结论

**没有现成框架可以直接 fork。核心 harness 自建，外围能力用现成库。**

原因有三条：

1. **出发点不同。** 本项目的设定是"先有一个在过日子的人，聊天只是他生活里的一种事件"。现有项目都反过来，是"消息驱动的 bot 加少量主动行为"，最接近的 MaiBot 也是这样。要在它们上面加生活模拟，就得改最核心的主循环，fork 基本得不到好处，还要跟着上游的高速迭代走，并受 GPL/AGPL 约束。
2. **关键能力都缺。** 现有项目都不把前瞻记忆（到点要主动兑现的约定）当作一等能力，没有多人隐私可见性，也没有让用户和 NPC 同构的关系与好感模型。这几块正是本产品最核心的东西。
3. **拟人效果主要靠策略和参数。** MaiBot 最有价值的部分是防抖、群聊查看频率、静默预测、表情包和错别字这些设计，可以对照它的文档自己重写，代码量在几百到几千行，不受 GPL 约束。

从 0 到 1 的难度：核心 harness 包括世界循环、记忆、关系、表达层、渠道抽象。MVP 预计在 1 万行代码以内【估算】。真正难的是调校"像不像人"，不在工程量上。基于 MaiBot 改造（约 2600 个文件、主循环与 prompt 深度耦合、每周发版）的成本会高于自建。

---

## 1. 框架调研

### 1.1 候选总览

适配度指与本项目需求的直接匹配程度，满分 5，不代表框架本身的好坏。

| 名称 | 语言 | Stars | 最近活动 | 许可证 | 适配度 | 结论 |
|---|---|---|---|---|---|---|
| MaiBot（麦麦） | Python | 7.1k | 2026-11，约每周一版 | GPL-3.0 | 4 | **最重要的设计参考**，不 fork |
| AstrBot | Python | 47k | 2026-11 | AGPL-3.0 | 2 | 偏功能型助手，可参考多平台适配器的思路 |
| AIRI | TS | 52k | 2026-11 | MIT | 2 | 侧重 Live2D 和语音，记忆仍是 WIP，没有 QQ 接入 |
| ElizaOS | TS | 20k | 2026-11 | MIT | 2 | 方向已漂移（agentic OS 和 crypto） |
| Letta | TS（letta-code） | 25k | 2026-11 | Apache-2.0 | 3（思路） | 旧版 V1 server 已退役，可借鉴 memory blocks 和 sleeptime 整合 |
| Generative Agents | Python | 22k | 2024-08 冻结 | Apache-2.0 | 3（思路） | 记忆流、反思、分层计划这套做法是事实标准 |
| Concordia（DeepMind） | Python | 1.9k | 2026-11 | Apache-2.0 | 3（思路/可抄） | Game Master 加实体组件，适合做世界事件和 NPC |
| AI Town（a16z） | TS + Convex | 11k | 2026-11 | MIT | 2 | 偏游戏 demo，与 Convex 绑定 |
| LangGraph | Py/TS | 45k | 2026-11 | MIT | 3（宿主） | 主循环是事件驱动的模拟内核，不是 DAG，收益不大 |
| Pydantic AI | Python | 21k | 2026-11 | MIT | 4（宿主） | 适合做 LLM 调用层：结构化输出、多模型、侵入性低 |
| Claude Agent SDK / OpenAI Agents SDK | Py/TS | 8.6k / 31k | 2026-11 | MIT | 3（子任务） | 适合"上网看看"这类隔离子 Agent，不适合当常驻主循环 |
| AutoGen | Python | 62k | 已归档 | MIT | 1 | 淘汰 |
| CrewAI / Agno / CAMEL / Langroid | Python | — | 活跃 | MIT/Apache | 1–2 | 偏任务编排，不适配 |

### 1.2 MaiBot 深度拆解

- **值得学（拟人聊天行为层）**
  - 消息防抖：分 fast、natural、steady 三档，区分同一人连发和换人发言，被 @ 时缩短等待。
  - 群聊"查看频率"：抽的是"看一眼"的概率，不是直接决定回不回。
  - 发言轮数配额与"还债"：发言多了要靠后面少说来抵，控制总发言量。
  - 静默预测：根据消息平均间隔预测下一条何时来，到点没人说话就抽签决定是否主动看一眼。
  - 群聊和私聊拆成两个场景。
  - 表情包语义匹配，并避免连续重复。
  - 表达风格学习和黑话挖掘。
  - 中文错别字生成。
  - 引用回复的概率公式。
  - 两层结构：Planner 用工具调用决定"做什么"，Replyer 负责"怎么说"。
  - 精读入口：`docs/chat-scenes.md`、`src/chat/debounce/README.md`、`src/maisaka/turn_trigger/README.md`、`src/A_memorix/README.md`
- **缺的部分**
  - 没有生活模拟。日程服务只负责到点唤醒。
  - 情绪模块在 0.12 版移除。
  - 没有好感或关系演化的状态变量。
  - "做梦"模块疑似已移除【未核实】。
- **风险**：主作者贡献 3991 次提交，第二名 839 次，bus factor 低；代码是 GPL-3.0。

---

## 2. 记忆系统

### 2.1 结论

**自建记忆层**，存储用 PostgreSQL + pgvector。以下项目只当设计参考：

| 参考对象 | 借鉴点 |
|---|---|
| Graphiti（33k，Apache-2.0） | 双时态事实：旧事实标记失效但不删除，能回答"他以前在 A 公司，现在在 B 公司" |
| Generative Agents | 检索打分（近因 × 重要度 × 相关度）；重要度累计超过阈值时触发反思 |
| Memobase（3k，近期放缓） | 用户画像加事件时间线；先缓冲再批量抽取，成本固定 |
| EverMemOS（14k）/ Letta | 离线"睡眠"整合，合并情景簇 |
| Mem0 v2（69k） | 只追加不覆写；语义、BM25、实体三路融合检索 |

不直接采用这些库的原因：

- 它们都没有带触发器的前瞻记忆，也没有"谁在场、谁可见"的隐私模型。
- 多数在写入时自己发起多次 LLM 调用，成本和延迟不受我们控制。
- Letta 已经转型，不适合当库嵌入。

基准情况：LoCoMo 和 LongMemEval 上各家都自报 90 分上下，已接近饱和，而且**不测**前瞻记忆、关系演化和隐私隔离。**需要自建评测集。**

### 2.2 建议的记忆分层

| 层 | 内容 | 要点 |
|---|---|---|
| L0 工作上下文 | 每轮现组装，约 2–4k token：角色状态、对方关系卡、到期意图、最近 N 轮、3–8 条检索记忆 | 刻意保持很小，对应"人的上下文窗口小" |
| L1 原始日志 `message` | 只追加 | 所有派生记忆的溯源 |
| L2 情景 `episode` | 一段对话或经历的摘要 | `witnesses`（在场者）、`scope`（private/group/self）、importance、emotion、strength（遗忘强度） |
| L3 语义事实 `fact` | 双时态三元组 | 冲突时标记失效，不删除 |
| L4 实体与关系 | `entity`（用户、NPC、群统一）、`relationship` | 好感、信任、熟悉度、印象摘要、变化历史及原因；**用户与 NPC 同构** |
| L5 前瞻意图 `intent` | "周四晚上问面试结果" | `trigger_at` / `trigger_condition`、状态机；**现有框架都没有** |
| L6 自传 | 自我经历、反思、自我叙事 | 自我叙事常驻 L0 |

- **隐私规则在检索层强制执行，不依赖 prompt。** 一条记忆只有在两种情况下能用于当前回复：它属于自我或公开知识；或者当前所有可见者都在它的 `witnesses` 里。
- **写入**：在线时只写 L1。会话空闲后做一次结构化抽取，产出 episode、fact、关系增量和意图。
- **睡眠整合**：每天一次，依次做反思、合并去重、重写印象、强度衰减、清理过期意图，并生成次日计划。
- **中文检索**：PostgreSQL 内置的全文检索不能分词中文，需要装 zhparser 或 pg_jieba，否则人名、昵称这类专有词的召回会失效。

---

## 3. QQ 接入

### 3.1 关键事实

- **NapCatQQ 已于 2026-11-12 删库**，仓库只剩 README，Docker 仓库返回 404。它曾是社区首选（12.9k star），现在不能再作为依赖。这说明个人号协议端随时可能整体消失，**架构必须支持随时替换协议端**。
- **QQ 官方机器人 API 不适用于本项目。** 主动推送从 2025-04-21 起下线；私聊只能在用户发消息后 60 分钟内被动回复，群聊只有 5 分钟；群里只能收到 @ 消息；账号有机器人标识。这和"像真人"的需求根本冲突，最多留作合规备选。
- go-cqhttp 已停止维护，OpenShamrock 仓库 404。

### 3.2 协议端对比

| 项目 | 状态 | 模式 | 对外协议 | 许可证 | 结论 |
|---|---|---|---|---|---|
| LuckyLilliaBot（LLBot，原 LLOneBot） | 活跃，v8.3.x | 有头（驱动官方 NTQQ）或纯协议 | OneBot11 / Milky / Satori | GPL-2.0 | **首选**。风险：需要"适配器授权码"，项目方能集中控制，已有授权码被封后又解封的案例 |
| Lagrange.Core V2（Lagrange.Milky） | 活跃，2026-11 有提交 | 纯协议（.NET） | Milky | GPL-3.0【未核实】 | **备选**。签名服务的来源不明 |
| Acidify | 活跃（124 star） | 纯协议（Kotlin） | Milky | GPL-3.0 | 观察 |

### 3.3 协议标准选 Milky

Milky v1.3 是强类型协议，提供 OpenAPI 和 JSON Schema，**LLBot、Lagrange、Acidify 三家都已实现，可以互相替换**。

- 已覆盖的拟人相关能力：文本、@、QQ 表情和超级表情、引用回复、按表情包样式发送图片、语音、撤回、**标记已读**、戳一戳、表情回应、修改资料、读取收藏的表情。
- 未覆盖：
  - "对方正在输入"状态。NapCat 曾有 `set_input_status`，LLBot 的 OneBot 扩展里有没有还需实测。
  - 主动加好友、主动加群。
  - QQ 空间。只能拿到 cookies 后调用 Web 接口。
  - 发送商城表情。

### 3.4 渠道层做法

- **不使用 NoneBot2、Koishi 或 AstrBot 作为渠道层。** 它们以命令和插件为中心，会抹平平台特有能力，和"常驻角色状态机"的模型不匹配。
- 自研服务直接用 WebSocket 接收 Milky 事件，用 HTTP 调用动作接口。
- 渠道抽象设计：
  - 每个渠道通过 `capabilities()` 声明自己支持的能力，核心层据此降级。例如不支持"正在输入"就只靠延时模拟。
  - **限流、风控熔断、防封参数放在渠道层**，按平台分别配置；核心层只表达意图。
  - 表情和贴纸映射也放在渠道层，核心层只给出"情绪标签加候选素材"。
  - 内部身份统一为 `channel:account:peer`，同一个真人在不同平台的账号通过联系人映射表合并。

### 3.5 防封要点（社区经验，未核实）

- 账号：用老号，实名并绑定手机，接入前先人工养号 1–2 周。
- 运行方式：优先 LLBot 有头模式，持久化设备信息。
- 网络：每个账号固定一个国内 IP。
- 行为：模拟打字节奏，夜间休息；全局和单个会话都要限频；主动找人和加好友加群每天控制在个位数。
- 异常处理：出现验证码、禁言或掉线时立即熔断，转为只收不发，并通知人工。
- 预案：准备备用账号，协议端可以热切换。

---

## 4. 运行时与技术栈

### 4.1 推荐技术栈

| 领域 | 推荐 | 备选 | 理由 |
|---|---|---|---|
| 语言 | **Python 3.12+、asyncio、Pydantic v2** | TypeScript | Agent、记忆、向量生态都以 Python 为先；参考对象 MaiBot 和 Concordia 也是 Python |
| 运行时 | **进程内 Actor（每个角色一个，带信箱、单写者）+ Postgres 定时器表 + 事件日志** | Restate Virtual Object（规模化后）、DBOS | 角色本质上是按 key 区分的有状态单写者，带持久定时器。Restate 的语义最贴合，但它是 BSL 许可，还要额外部署服务，MVP 阶段先自建并抽象出接口 |
| 定时器 | `timers` 表 + `SELECT … FOR UPDATE SKIP LOCKED` + LISTEN/NOTIFY | APScheduler（只用于全局 cron） | Celery、arq 等任务队列没有"按 key 的状态"语义 |
| 存储 | **PostgreSQL 16+、pgvector 0.8.x、中文分词扩展** | SQLite（只用于测试夹具） | 一个事务里同时处理关系、向量、全文检索和 JSONB；sqlite-vec 仍是 alpha，而且单写者无法应对并发 |
| 缓存 / 队列 | 暂不需要 | Redis/Valkey（多机部署后） | — |
| LLM 接入 | **自写 ModelRouter（按用途路由：chat / life_tick / reflect / judge / browse）+ 官方 SDK 或 OpenAI 兼容接口** | Pydantic AI | **LiteLLM 不作为核心依赖**：它在 2026-03 和 2026-10 两次发生供应链事件 |
| 对话模型 | Claude Sonnet 5.5 / Opus 5.5、Kimi K3、doubao-seed-character、qwen-plus-character，**通过盲测选定** | Gemini 4 | 通用中文榜单不能代表口语自然度，必须自己评测；全部做成可配置 |
| 后台模型 | DeepSeek flash、Claude Haiku 5.5、qwen-flash | — | 生活循环的调用量大，必须用便宜模型 |
| 浏览 | **以 RSSHub 和 API 信息流为主**，加 Playwright 固定脚本 | browser-use、Stagehand、computer use（少量） | 让角色按兴趣"刷"信息流、写看后感存入记忆，成本最低也最容易回放；开放式浏览和 computer use 每次截图约 1–2k token，只在必要时用 |
| 观测 | **自建思维日志**（每次唤醒的原因、候选、选择和理由）+ OpenTelemetry + Phoenix | Langfuse（自托管较重） | 领域层的"她为什么已读不回"比 LLM 调用追踪更重要 |
| 评测 | 回放回归 + 行为统计 + 盲测 + CharacterBench | — | 见 4.3 |

### 4.2 模型参考价格（每百万 token，输入 / 输出）

| 模型 | 价格 | 备注 |
|---|---|---|
| Claude Opus 5.5 | $4 / $20 | thinking 不能关闭，只能调低 effort，对话延迟需要实测 |
| Claude Sonnet 5.5 | $2 / $10 | — |
| Claude Haiku 5.5 | $0.10 / $0.50 | — |
| DeepSeek flash | $0.15–0.30 / $0.60–1.20 | 缓存命中极便宜，闲时半价 |
| qwen-plus-character | ¥0.8 / ¥2 | 原生支持群聊模拟和连续发言 |
| doubao-seed-character | ¥0.8 / ¥2 | — |

LMArena 中文榜（2026-11-22）：Gemini 4 系列占前三，Claude Opus 5.5 第 5，Kimi K3 第 15。

注意：
- Kimi K2 系列将在年底下线。
- Claude 在国内的网络访问可能有问题，需要准备备用路由。

### 4.3 "像不像人"怎么评

- **回放回归**：录制事件流（收到的消息、LLM 响应、抓取结果），回放时得到确定的结果，用作行为回归测试。
- **行为统计**：回复延迟分布、每轮消息条数和长度、主动发起的比例、句式重复率、表情使用率，与真人聊天记录对照。
- **一致性埋点**：周一提到"周四面试"，检查周四有没有问、语气是否合适；私聊内容有没有泄露到群里；人设是否漂移。
- **盲测**：两个版本配对比较，由真人或 LLM 裁判判断。离线可以参考 CharacterBench。

---

## 5. 建议的工程结构

```
core/          Clock（可注入/冻结）、种子随机数、类型化 EventBus（持久化到 events 表）、DI
actor/         CharacterActor（信箱、状态机：醒着/忙碌/睡觉）、TimerService
world/         世界时钟、作息与日程、世界事件、NPC（参考 Concordia 的 GM + 组件）
cognition/     感知 → 评估（情绪/关系增量）→ 决策（Planner）→ 生成（Replyer）
memory/        L1–L6 存取、检索（RRF 混合 + 隐私过滤）、睡眠整合
relationship/  实体与关系状态（用户/NPC 同构）、情绪
expression/    拟人发送：防抖、打字延迟、分条、表情包、已读不回、发言配额（参考 MaiBot）
capabilities/  插件：web_feed、browser、search…… 每个插件声明权限、模型路由和成本标签
channels/      qq_milky（一期）、cli_sim（本地模拟私聊/群聊，用于测试）、以后接其他平台
llm/           ModelRouter、录制/回放缓存（cassette）、预算熔断
config/        characters/*.yaml（人设、作息、兴趣、模型路由），用 Pydantic 校验
```

确定性回放的三个前提：
- Clock 可以注入；
- 随机数带种子；
- 所有外部 I/O 都作为事件录制，回放时直接读取。

---

## 6. 主要风险

| 风险 | 影响 | 应对 |
|---|---|---|
| QQ 协议端消失或封号 | 渠道中断 | 用 Milky 抽象，LLBot 和 Lagrange 双端契约测试；准备备用账号；风控熔断 |
| LLBot 授权码被集中控制 | 供应链风险 | 保持随时能切到 Lagrange 的能力 |
| 后台生活循环成本线性增长 | 成本失控 | 便宜模型、事件驱动唤醒（不轮询）、按角色设预算、自适应调整频率 |
| 模型下线或价格变化 | 行为漂移 | 全部可配置，换模型前跑回放回归 |
| LLM 本身的不确定性 | 无法完全复现 | 录制回放能复现，重新生成不能 |
| 社交平台反爬 | 浏览能力不稳定 | 优先 RSS 和 API，失败时降级 |
| 依赖供应链 | 安全风险 | 锁定版本和哈希，避免把 LiteLLM 作为核心依赖 |

## 7. 待实测项

1. LLBot 授权码的获取条件，以及它是否支持"正在输入"状态。
2. Lagrange 签名服务的来源与许可证。
3. 候选对话模型的中文闲聊和角色扮演盲测，同时测延迟（尤其是 Opus 5.5 不能关闭 thinking 的情况）。
4. RSSHub 的 B 站、微博、知乎路由是否需要 cookie；小红书是否有可用的信息源。
5. 中文分词扩展（zhparser / pg_jieba）的维护现状。

## 8. 建议的下一步

1. 写架构设计文档：模块边界、核心数据结构（记忆表、关系、意图、事件）、主循环时序。
2. 搭建 MVP 骨架：一个角色、`cli_sim` 本地模拟渠道、世界循环、记忆和意图、表达层。**先不接 QQ**，验证"周一提面试，周四主动问"这个闭环。
3. 接入 QQ（LLBot + Milky），用小号进行灰度测试。

## 主要来源

- MaiBot https://github.com/Mai-with-u/MaiBot ｜ AstrBot https://github.com/AstrBotDevs/AstrBot ｜ Concordia https://github.com/google-deepmind/concordia ｜ Generative Agents https://github.com/joonspk-research/generative_agents ｜ Letta https://github.com/letta-ai/letta-code
- Graphiti https://github.com/getzep/graphiti ｜ Mem0 https://github.com/mem0ai/mem0 ｜ Memobase https://github.com/memodb-io/memobase ｜ EverMemOS https://github.com/EverMind-AI/EverMemOS ｜ LongMemEval https://github.com/xiaowu0162/LongMemEval
- NapCat 删库 https://github.com/NapNeko/NapCatQQ/commits/main ｜ LLBot https://github.com/LLOneBot/LuckyLilliaBot ｜ Lagrange https://github.com/LagrangeDev/Lagrange.Core ｜ Milky https://milky.ntqqrev.org/ ｜ QQ 官方机器人文档 https://github.com/tencent-connect/bot-docs
- Restate https://docs.restate.dev/concepts/services ｜ DBOS https://docs.dbos.dev ｜ pgvector https://github.com/pgvector/pgvector ｜ sqlite-vec https://github.com/asg017/sqlite-vec ｜ LiteLLM 安全事件 https://docs.litellm.ai/blog/security-incident-oct-21-2026
- Pydantic AI https://github.com/pydantic/pydantic-ai ｜ RSSHub https://github.com/DIYgod/RSSHub ｜ Phoenix https://github.com/Arize-ai/phoenix ｜ CharacterBench https://github.com/thu-coai/CharacterBench ｜ LMArena 中文榜 https://arena.ai/leaderboard/text/chinese
