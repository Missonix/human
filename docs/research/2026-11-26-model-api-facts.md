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
- 用量字段包括 `prompt_tokens_details.cached_tokens` / `cached_read_tokens`，可以用来看缓存是否命中。这次的短提示词没有命中；长前缀的缓存效果在 M1 实测。
- **OpenDesign 不提供向量模型**：`/v1/embeddings` 返回 `model_not_found`。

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
  - GLM-5.3、5.3-Flash、5.3-FlashX 按官方文档**不能关闭思考**，最低只能设 low。实测经 OpenDesign 调 glm-5.3-flash 时，"在干嘛"这类短问题几乎没有思考 token，长对话的情况到 M1 再测。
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
| 对比测试 | 聊天路由候选：`deepseek-v4-flash`、`deepseek-v4.1-flash`、`glm-5.3-flash`、`glm-5.2`（关思考）。M2 小对比，M6 用评测集定稿 |

## 来源

- OpenDesign 帮助文档：https://open-design.ai/zh/help/cloud-api/
- DeepSeek：https://api-docs.deepseek.com/zh-cn/quick_start/pricing ，https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/ ，https://api-docs.deepseek.com/zh-cn/guides/json_mode/ ，https://api-docs.deepseek.com/zh-cn/guides/vision/ ，https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/
- 智谱：https://docs.bigmodel.cn/cn/guide/start/model-overview ，https://docs.bigmodel.cn/cn/guide/start/pricing ，https://docs.bigmodel.cn/cn/guide/capabilities/thinking-mode ，https://docs.bigmodel.cn/cn/guide/capabilities/struct-output ，https://docs.bigmodel.cn/cn/guide/models/embedding/embedding-3
- LMArena 中文榜：https://arena.ai/leaderboard/chat/text/chinese
