# 模型接入事实：OpenDesign、DeepSeek 与 GLM

- 日期：2026-11-26
- 用途：一期 AI 调用层（架构第 9 节、计划 M1）的依据
- 来源说明：
  - "实测"：2026-11-26 用项目的 OpenDesign key 实际调用得到的结果；
  - "官方文档"：DeepSeek、智谱官方文档的核对结果，原文链接见文末。

---

## 1. 接入方式：OpenDesign Cloud（实测）

| 项目 | 内容 |
|---|---|
| 接口格式 | OpenAI 兼容的 Chat Completions |
| 地址 | `https://amr-link.open-design.ai/v1`（模型列表 `/models`，对话 `/chat/completions`） |
| 认证 | `Authorization: Bearer <key>`。key 放在本机 `.env` 的 `OPENDESIGN_API_KEY` 中，`.env` 已加入 `.gitignore` |
| 可用模型 | 这个 key 能用 62 个模型，下文只列与项目相关的 |
| 额度 | API 和 OpenDesign 客户端共用同一个工作空间的额度；单次请求上限 50 MiB（官方帮助文档） |
| 限流 | 没有公开数字。我们自己限制并发（全局 2–3 个），遇到 429 就退避重试 |
| 价格 | `/models` 只给出档位（low / medium / high），不给每 token 价格。实际扣费以 OpenDesign 账户为准 |

### 1.1 相关模型（实测 `/models`）

| 模型 ID | 输入 | 成本档位 | 能力档位 | 输出上限 | 备注 |
|---|---|---|---|---|---|
| `deepseek-v4-flash` | 文本 | medium | standard | 32K | 你点名的对比对象 |
| `deepseek-v4.1-flash` | 文本、图片 | **low** | advanced | 128K | OpenDesign 默认模型，比 v4-flash 新 |
| `deepseek-v4.1-flash-eco` | 文本 | low | advanced | 128K | 更便宜的变体，具体区别未查到 |
| `deepseek-v4-flash-vision-exp` | 文本、图片 | medium | standard | 32K | 实验版 |
| `deepseek-v4-pro` | 文本 | high | advanced | 128K | 贵 |
| `glm-5.3-flash` | 文本、图片、视频 | **low** | advanced | 32K | — |
| `glm-5.3-flashx` | 文本、图片、文件、视频 | medium | advanced | 32K | 官方称速度更快 |
| `glm-5.2` | 文本 | high | advanced | 32K | 贵 |

上下文长度都在 1M 左右，我们每次只用几千 token，用不到这个上限。

### 1.2 冒烟测试（实测，短提示词，"在干嘛"）

| 调用 | 耗时 | 思考 token | 回复 |
|---|---|---|---|
| deepseek-v4-flash（默认） | 2.9s | 108 | 躺着刷抖音呢 好无聊啊 |
| deepseek-v4.1-flash（默认） | 3.5s | 107 | 刷剧呢嘿嘿 你呢 |
| deepseek-v4.1-flash + `reasoning_effort: "none"` | **2.0s** | **无** | 刚下课 在宿舍躺尸 |
| glm-5.3-flash（默认） | 2.9s | 无 | 刚下课 在吃麻辣烫 |
| glm-5.2（默认） | 7.0s | 426 | 在寝室躺着追剧 你呢 |
| glm-5.2 + `reasoning_effort: "none"` | **2.5s** | **无** | 刚下课 在纠结吃啥 |
| deepseek-v4.1-flash + `response_format: json_object` | 2.5s | 87 | `{"reply": "窝宿舍刷剧呢 你咧", "mood": "悠闲"}` |
| glm-5.3-flash + `response_format: json_object` | 3.9s | 22 | `{"reply": "刚下课在回宿舍路上", "mood": "轻松"}` |

**结论**

- **关思考用 `reasoning_effort: "none"`**，经 OpenDesign 透传有效。官方文档里的 `thinking: {type: "disabled"}` 经 OpenDesign 传过去**不起作用**（实测思考 token 照样产生）。
- 思考过程的原文**不会返回**，只在 usage 里计入 `reasoning_tokens`。
- `response_format: json_object` 在 DeepSeek 和 GLM 上都能用。
- 用量字段包括 `prompt_tokens_details.cached_tokens` / `cached_read_tokens`，可以用来看缓存是否命中。这次的短提示词没有命中；长前缀的缓存效果见 1.3，M1 实测命中约 97%。
- **OpenDesign 不提供向量模型**：`/v1/embeddings` 返回 `model_not_found`。

### 1.3 M1 实测（2026-11-26，经 OpenDesign）

**怎么测的**：用 `humanctl llm bench`，在排练库上跑。每个模型发 6 次请求，同时最多 3 个。每次请求的前面是同一段约 6000 字的人设长文（人物画像的开头部分），后面接一句不同的结尾。思考模式都关掉（`reasoning_effort: none`）。

**长前缀和缓存**：

| 模型 | 平均输入 token | 平均缓存命中 | 第 2 次起的命中比例 | 耗时 P50 / P95 | 6 次估算花费 |
|---|---|---|---|---|---|
| deepseek-v4.1-flash | 3791 | 3093 | 97.9% | 2.3 / 2.7 秒 | ¥0.0053 |
| glm-5.3-flash | 4073 | 3307 | 97.4% | 2.8 / 5.2 秒 | ¥0.0093 |

- **缓存命中**：经 OpenDesign 调用，长前缀的缓存是生效的。从第 2 次请求开始，约 97% 的输入命中缓存。所以把人设、说话规则这些不变的内容放在最前面，确实能省钱。
- **花费**：按 6000 字前缀算，一次聊天回合约 ¥0.001（DeepSeek）到 ¥0.0015（GLM）。比原来的粗估（约 ¥0.005–0.007）低，主要因为缓存命中。花费按官方直连价估算，OpenDesign 的实际扣费以账户为准，回复里没有扣费字段。
- **思考 token**：glm-5.3-flash 设了 `reasoning_effort: none` 仍然产生少量思考 token，6 次一共 141 个，和官方文档"不能关闭思考"一致。deepseek-v4.1-flash 关掉后没有思考 token。

**其他实测发现**（来自 M1 的 live 测试和 `ping`）：

- `deepseek-v4.1-flash` 和 `glm-5.3-flash` 都接受 `reasoning_effort` 取 `none` 和 `low`。
- **截断信号不可靠**：这两个主力模型设 `max_tokens = 5` 时，回复里**没有 `finish_reason`**。`glm-5.2` 会返回 `length`，但报的输出 token 是 16，多于设定的 5。所以不能只靠 `finish_reason` 判断"被截断"。
- 用量里 `prompt_tokens_details.cached_tokens` 和 `cached_read_tokens` 同时出现。思考 token 在 `completion_tokens_details.reasoning_tokens` 里，部分回复没有这一项。
- 短提示词的单次 `ping` 耗时：deepseek-v4-flash 1.5 秒，deepseek-v4.1-flash 1.7 秒，glm-5.3-flash 3.3 秒，glm-5.2 2.3 秒。

### 1.4 第一轮盲评（2026-11-27，排练库）

**怎么评的**：

- 3 段跨天私聊脚本：刚加好友的同学、朋友说周四面试、深夜和白天的聊天。
- 每段脚本由 4 个候选模型各跑一遍，每个模型 30 轮，每轮只试一次，不修复，也不换备用。
- 负责人在不知道是哪个模型的情况下打分：1 = 一眼 AI，5 = 就是真人。
- 回复的统计用规则自动算出来，只作粗略参考。

| 模型 | 盲评平均分 | 平均每轮条数 | 导师腔句数 | 格式失败 | 30 轮花费 | 平均耗时 |
|---|---|---|---|---|---|---|
| deepseek-v4.1-flash | **2.67** | 4.0 | 2 | 0 | ¥0.08 | 2.1 秒 |
| glm-5.2 | 2.33 | 4.2 | 4 | 5 | ¥0.33 | 3.0 秒 |
| deepseek-v4-flash | 2.33 | 3.9 | 3 | 0 | ¥0.04 | 1.8 秒 |
| glm-5.3-flash | 2.00 | 3.2 | 5 | 0 | ¥0.06 | 4.6 秒 |

**结论**：

- 四个模型的分数差别不大，下面这些问题每个模型都有。我们判断主要和人设、提示词有关，而不是模型本身的问题，这一点要等 M2c 之后的盲评来验证：
  - 每轮几乎都发好几条：113 轮发了话的回复里，没有一轮只发 1 条，62 轮发了 4 条以上；
  - 对方已经换了话题，还追着问同一件事；
  - "随时找我""别一个人闷着"这类导师腔。
- 另有一项是待验证的假设："什么都回，还会主动交代自己在干嘛"。深夜开场那一轮，4 个版本里有 2 个先交代了自己在干嘛，另外 2 个是分享类似经历，或者直接问对方。
- 两个数字的更正（2026-11-27 Astra 复核时指出）：
  - 初步分析里说"33–47% 的回合在反问对方"，用的规则太宽松。按 M2c 定稿的句尾规则重算，四个模型分别是 4/24、4/30、10/30、6/29（约 13–33%）。两轮比较时要用同一条规则，并写明实际分母。
  - 7 个"已读，没回"里，有 5 个其实是格式失败，并不是她自己选择不回。
- 修正放在 M2c（说话方式调优）里做，做完重跑盲评。
- 聊天的默认模型暂时保持 `deepseek-v4.1-flash`。它分数最高、速度快、价格低，也没有格式失败。`glm-5.2` 贵 4 倍，还有 5 次格式失败。
- 负责人补充：像真人不等于回得越短越好。她对朋友有温度，只是要用朋友的方式表达。

### 1.5 第二轮盲评（2026-11-27，M2c 之后，排练库）

**怎么评的**：同样 3 段脚本、4 个候选模型。和第一轮比改了三处：人设（"她平时怎么回消息"和 6 段新样例）、提示词、把对方连发的几条合成一组（每段 8 组，共 24 组）。所以两轮只能比较整体版本，不能把差异归给某一项。中间作废过一轮：格式不合格 23/96，修完格式再跑，这一轮是 1/96。

| 模型 | 第二轮 | 第一轮 | 👍 / 👎 | 平均每组条数 | 24 组花费 |
|---|---|---|---|---|---|
| glm-5.3-flash | **3.33** | 2.00 | 19 / 4 | 2.6 | ¥0.064 |
| glm-5.2 | 3.00 | 2.33 | 14 / 4 | 2.5 | ¥0.294 |
| deepseek-v4-flash | 1.67 | 2.33 | 8 / 11 | 2.9 | ¥0.029 |
| deepseek-v4.1-flash | 1.00 | 2.67 | 4 / 17 | 2.7 | ¥0.031 |

**结论**：

- 两个 GLM 模型明显上升，两个 DeepSeek 模型下降。每个模型每段只有一个样本，排名还不稳。
- 负责人点名的三个问题（评审原文存在 `var/blind/2026-11-27-m2c-2/owner-result.txt`）：
  - **过度形容**：最容易看出 AI。例如"这湿冷是往骨头里钻的""越翻越难受"。
  - **过度关心、追问和引导话题**：例如"想说了再回我 不想说也没事""说点没用的 你最近有啥乐的没""周四记得跟我说一声"，后者在前面已经说过一次。
  - **AI 措辞**：例如"xx最稳""吱一声""门儿清""别跑空""帮我多吃两口""你具体哪块最卡"。
- 被点赞的样子：简单直接（"去吧""周四加油！"），说记不清（"我真记不清名字了"，再让对方去小红书搜），带自己的情绪和小抱怨（"我这也一堆人劝考编 烦死"），轻松的玩笑（"红薯拿手里不就正好暖手[狗头]"）。
- 第一轮的主要问题基本消失：一组只回一条的少了 4 条以上的；没出现自我汇报；回提旧话题只有零星几次。
- **自动指标漏得多**：负责人明确打了"导师腔／太客气"或"追问／回提"标签的 👎 有 12 条，按消息编号取交集，规则只抓到 2 条。"吱一声""别跑空""跟我说一声"这类说法抓不到；"湿冷是真的很离谱"被误判成回提。规则只能当粗筛。
- 先不换默认模型。下一轮修正后再比较一次，同时看 GLM 的格式稳定性。

### 1.6 第三轮至第八轮盲评与私聊模型定案（2026-11-28 至 2026-12-02）

**背景与全量可用性排查**：

- 2026-11-28 完成 M2d 第三轮盲评（`var/blind/2026-11-28-m2d`，旧 4 模型、4 场景 128 组，花费 ¥0.51）：`glm-5.2` 均分 3.00（7.1 👎/百条）领先于 `glm-5.3-flash`（2.25）、`deepseek-v4.1-flash`（2.25）和 `deepseek-v4-flash`（1.75）。
- 2026-12-01 对 OpenDesign `/models` 中全部 49 个文本模型执行实测探针：34 个高档/旗舰模型（含 `glm-5.2`、`glm-5.4`、Claude Opus/Sonnet、Gemini 4、GPT-6 Sol/Astra）返回 HTTP 402 `insufficient_balance`；**15 个模型有额度可用**。去掉 3 个老/eco DeepSeek 变体后，保留 12 个模型同台横评，并随后淘汰后半区 6 个模型（`mimo-v2.6-pro`、`glm-5.3-flash`、`hy4-preview`、`gpt-6-luna`、`claude-haiku-5.5`、`minimax-m3.1-flash`），聚焦保留 6 强完成全光谱盲测。
- **跨厂商兼容实测补充**：
  - `minimax-m3.1-flash` 拒收 `reasoning_effort = "none"`（最低 `"minimal"`）；因此 `ModelConfig` 增加通用的 `min_reasoning_effort` 下限机制，在 `LLM._request` 统一提升生效档位。
  - `hy4-preview` 传 `"low"` 会耗光输出额度且偶发网关失败；`claude-haiku-5.5` 传 `"low"` 易包裹 markdown fence 且成本偏高；`kimi-k2.7-code` 传 `"none"` 仍带少量思考 token。

**泛化优化与全光谱 18 场洁净盲评排名（1 = 一眼 AI，5 = 就是真人）**：

期间完成了泛化人设重构（按亲疏区分温度与脑补克制、亲近关系受冷观察反应、熟人粗俗用语分寸）、发言人视角统一（历史与样例统一为 `我 / 对方`，消除长对话第三人称「她」引发的角色反转）以及显式时间感知引擎（UTC 瞬时计算历史时间分隔与客观尾注，消除 LLM 日期减法盲区）。

6 强模型在 5 组共 18 个洁净场景（旧 4 场优化后 `01–04`、全新普通 4 场 `05–08`、动态感情 4 场 `i01–i04`、动态边界 4 场 `i05–i08`、长周期显式时间感 v3 `i09–i10`）中的盲评结果：

| 排名 | 模型 | 旧 4 场 | 普通 4 场 | 感情 4 场 | 边界 4 场 | 长周期 v3（2 场） | 18 场总均分 | 5 分数 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`deepseek-v4-pro`** | **4.75** | **5.00** | 3.50 | 4.00 | **4.50** | **4.33** | **11 / 18** |
| **2** | **`mimo-v2.6-flash`** | 3.75 | 3.25 | 4.50 | **4.50** | 3.00 | **3.89** | 7 / 18 |
| **3** | **`kimi-k2.7-code`** | 3.25 | 3.25 | **4.75** | 4.00 | 3.00 | **3.72** | 4 / 18 |
| 4 | `hy4-flash` | 3.25 | 3.75 | 3.75 | 3.75 | 2.50 | 3.50 | 3 / 18 |
| 5 | `hy4` | 4.25 | 3.25 | 3.75 | 3.00 | 3.00 | 3.50 | 4 / 18 |
| 6 | `deepseek-v4.1-flash` | 3.50 | 3.00 | 4.25 | 3.75 | 2.50 | 3.50 | 3 / 18 |

**定案结论（2026-12-02 负责人确认）**：

- **`[routes.chat]` 主力模型定案为 `deepseek-v4-pro`（`reasoning_effort = "none"`）**：在日常、吵架（全场最佳）、骚扰/抬杠（全场最佳）、长周期闺蜜/恋人（连续两轮唯一 5 分）均展现断层优势，稳定性与性价比兼具。
- **`[routes.chat]` 备用（fallback）定案为 `mimo-v2.6-flash`（`reasoning_effort = "none"`）**：总榜第 2、边界场景冠军（4.50）、感情场景强（4.50）且成本极低。
- **非聊天后台路由**（`group_filter`、`offense_check`、`schedule`、`consolidate`、`digest`、`life_detail`、`browse`、`vision`）继续保持低成本且支持图片的 `deepseek-v4.1-flash` 为主。
- **多人群聊验证（2026-12-02 已完成，`var/blind/2026-12-02-group-top3-v2`）**：用前 3 强（`deepseek-v4-pro`、`mimo-v2.6-flash`、`kimi-k2.7-code`，群演固定 `deepseek-v4-pro`）实跑 2 场 8 拍跨天多人群聊（`g01` 熟人约饭群、`g02` 毕业班活动群，共 6 条独立链）。群演 48/48 零中止，候选 45/48 有效决策（`deepseek-v4-pro` 16/16 零错、¥0.09；`kimi-k2.7-code` 16/16 零错、¥0.32；`mimo-v2.6-flash` 13/16、¥0.07，其中 `g02` 3 拍格式失败）。三者均实现旁聊克制、亲疏区分与引用/`@` 能力；负责人复核整体表现无明显问题、不再逐条打分，维持 `[routes.chat]` 主力 `deepseek-v4-pro` + 备用 `mimo-v2.6-flash` 定案不变。

## 2. 官方文档要点（DeepSeek、智谱）

经 OpenDesign 调用时，这些能力能否透传，以第 1 节的实测为准；没测过的，到 M1 再验证。

### 2.1 DeepSeek

- **改名**：官方 ID 已改为 `deepseek-flash`（对应 V4.1-Flash-1017）。旧名 `deepseek-v4-flash` 仍可调用，但会被路由到新模型。经 OpenDesign 时，`deepseek-v4-flash` 和 `deepseek-v4.1-flash` 是两个独立的 ID。
- **思考**：默认开启。官方的关闭方式是 `thinking` 或 `reasoning_effort: none`。**带工具调用时，必须回传历史轮的 reasoning_content，否则返回 400。** 我们的设计不用工具调用，而是用结构化输出，所以避开了这个问题。
- **结构化输出**：只有 `json_object`，没有 `json_schema`，提示词里必须出现 "json" 并给出样例。已知问题：输出无法识别为 JSON 时，content 会变成空白，但 finish_reason 仍然是 stop，这时需要重试。
- **采样参数**：`temperature` 范围 0–2，思考模式下无效；flash 在非思考模式下 `top_p` 固定为 1。
- **图片**：支持 JPEG、PNG、GIF、WebP，每张图最多 1024 token。
- **没有向量模型**。
- **价格**（官方直连，元 / 百万 token，空闲 / 高峰，仅供参考）：flash 输入缓存命中 0.02 / 0.04，未命中 1 / 2，输出 4 / 8。

### 2.2 智谱 GLM

- **思考**：
  - GLM-5.3、5.3-Flash、5.3-FlashX 按官方文档**不能关闭思考**，最低只能设 low。实测经 OpenDesign 调 glm-5.3-flash 时，"在干嘛"这类短问题几乎没有思考 token。M1 用 6000 字长前缀、设 `reasoning_effort: none` 实测，6 次仍共产生 141 个思考 token（见 1.3），和官方文档一致。
  - GLM-5.2 可以关闭思考。
- **结构化输出**：只有 `json_object`，没有 `json_schema` / strict；`tool_choice` 只支持 auto。
- **采样参数**：`temperature` 范围 **0–1**，和 DeepSeek 不同，所以采样参数不能两家共用一套。
- **图片**：只支持 jpg、png（**不支持 GIF**），每张小于 5MB。GIF 表情包要先抽一帧转成 PNG。
- **向量模型**：`embedding-3` 支持 1024 维，价格 0.5 元 / 百万 token。需要智谱官方 key，**OpenDesign 上没有**。
- **价格**（官方直连，元 / 百万 token，输入 / 输出 / 缓存命中，仅供参考）：

  | 模型 | 价格 |
  |---|---|
  | glm-5.3-flash | 0.8 / 2.8 / 0.23 |
  | glm-5.3-flashx | 2 / 7 / 0.57 |
  | glm-5.2 | 8 / 28 / 2 |

- **角色扮演专用模型** charglm-4 和 emohaa 的文档页还在，但已经不在模型列表和价格页里，OpenDesign 上也没有。**不考虑。**

### 2.3 公开榜单（仅供参考）

LMArena 中文榜（2026-11-22）：GLM-5.3-Flash 1530 分，DeepSeek-V4-Flash 1470 分（旧版）。这是通用中文对话榜，不代表闲聊和角色扮演的效果，以我们自己的盲测和评测集为准。

## 3. 对设计的影响

| 事项 | 做法 |
|---|---|
| 接入 | 一期所有模型都经 OpenDesign 调用；厂商接口层保留，以后可以改为直连官方 |
| 思考开关 | 每个路由在配置里写 `reasoning_effort`：便宜路由和聊天路由先用 `none`，排日程、整理用 `low` 或默认，实测后再调 |
| 结构化输出 | 统一用 `json_object`，提示词里给出 JSON 样例；返回结果一律用 Pydantic 校验；空白或不合法就修一次或重试 |
| 采样参数 | 不依赖采样参数，随机性由我们自己的代码控制；需要时按厂商分别设置 |
| 看图 | 用 `deepseek-v4.1-flash` 或 `glm-5.3-flash`；GIF 先抽一帧转 PNG |
| 向量 | **本地向量模型**，默认 bge-m3（1024 维），在你的 Mac 上运行，不花钱，也不需要额外的 key。具体用哪个库在 M4 定，并验证中文效果。备选：智谱 `embedding-3`，需要单独申请智谱官方 key |
| 聊天路由定案 | 2026-12-02 经 18 场私聊全光谱盲评 + 2 场前 3 强多人群聊动态实测定案：`[routes.chat]` 主力 `deepseek-v4-pro`、备用 `mimo-v2.6-flash`（均关思考）；其余后台路由保留 `deepseek-v4.1-flash` |

## 来源

- OpenDesign 帮助文档：https://open-design.ai/zh/help/cloud-api/
- DeepSeek：https://api-docs.deepseek.com/zh-cn/quick_start/pricing ，https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/ ，https://api-docs.deepseek.com/zh-cn/guides/json_mode/ ，https://api-docs.deepseek.com/zh-cn/guides/vision/ ，https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/
- 智谱：https://docs.bigmodel.cn/cn/guide/start/model-overview ，https://docs.bigmodel.cn/cn/guide/start/pricing ，https://docs.bigmodel.cn/cn/guide/capabilities/thinking-mode ，https://docs.bigmodel.cn/cn/guide/capabilities/struct-output ，https://docs.bigmodel.cn/cn/guide/models/embedding/embedding-3
- LMArena 中文榜：https://arena.ai/leaderboard/chat/text/chinese
