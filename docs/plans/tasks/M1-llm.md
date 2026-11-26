# 任务说明：M1 AI 调用层

- 执行：Codex gpt-6.2-sol（Ultra）。评审：gpt-6.2 Astra。验收：Claude。
- 分支：`m1-llm`（基于已合入 M0 的 main）。只在这个分支上提交。
- 依据：
  - [一期开发计划 M1](../2026-11-26-phase1-plan.md)
  - [技术架构](../../architecture/overview.md) 第 3.1 节（时钟）、第 9 节（AI 调用层）
  - [模型接入事实](../../research/2026-11-26-model-api-facts.md)
  - `.codex/AGENTS.md` 的"开发约定"一节
- 这是一次性的任务规格。M1 验收后，有效结论并入架构文档或 `AGENTS.md`，本文件归档。

---

## 1. 目标

以后所有用到 AI 的地方（聊天、提炼、排日程、看图……）都通过这一层调用模型。做完以后：

1. 业务代码只说明三件事：用途（路由）、上下文、要什么结构的结果。用哪个模型、怎么重试、失败了怎么办，由这一层决定。
2. 每次请求都记账：用途、模型、token、花费、耗时、成败。完整的输入和输出另外保存 30 天。
3. 预算闸门和网关熔断生效。预算分软上限和硬上限，在途的调用也计入；上限的具体数字先留空。
4. 测试不花钱：假模型按脚本返回结果，录制过的真实回复可以反复回放。
5. 能用命令真实调用一次（`ping`），也能做一次有上限的小规模实测（`bench`）。

## 2. 技术选型（已定，不要更换）

| 项 | 选择 |
|---|---|
| 调用 | `openai` Python SDK 的 `AsyncOpenAI`，`base_url` 指向 OpenDesign。关闭 SDK 自带的重试（`max_retries=0`），HTTP 超时显式设置。重试由本层控制 |
| HTTP 测试 | 把 `httpx.MockTransport` 注入给 `AsyncOpenAI(http_client=...)`，不联网 |
| 不引入 | LangChain、LiteLLM、instructor 等框架 |
| 新依赖 | `openai`、`httpx`，直接声明，用当前最新稳定版 |

## 3. 范围

**允许新建或修改的文件**：

| 路径 | 职责 |
|---|---|
| `src/human/llm/**` | AI 调用层 |
| `src/human/store/llm_ledger.py`（文件名可以调整） | 调用记录、预算查询 |
| `src/human/store/migrations/0002_*.sql` | 调用记录表的补充 |
| `src/human/core/events.py`、`src/human/core/errors.py` | 新增事件类型和错误类型 |
| `src/human/config.py` | 读取 `config/llm.toml` 和 `OPENDESIGN_API_KEY` |
| `src/human/cli/main.py` | `humanctl llm ...` 命令 |
| `config/llm.toml`、`config/*.toml` | 路由、模型、价格、熔断、预算 |
| `tests/**` | 测试和录制文件 |
| `pyproject.toml`、`uv.lock`、`Makefile`、`README.md` | 依赖和命令 |

**不能碰的文件**：

- `docs/**`、`.claude/**`、`.codex/**`、`characters/**`、`.env`、`.gitignore`；
- `src/human/core/clock.py`。时钟接口不够用时，停下来汇报，不要自己改；
- 已经执行过的迁移 `0001_init.sql`。

**本期不做**：

- 运行时、信箱、思考任务（M2）；
- 各路由的业务兜底（从 M2 开始）。本层只抛出明确的失败类型；
- 人设提示词（M3）；
- 本地向量模型（M4）。本期只做向量接口和假向量；
- GIF 转 PNG、真实看图（M6）。本期只让消息格式支持图片；
- OTel 导出、第三家厂商、出戏标注 `mark`（M7）。

## 4. 具体要求

### 4.0 直接复用 M0 的现有代码

| 需要 | 用这个 |
|---|---|
| 读配置、读密钥 | `human.config.load_config`。API key 沿用数据库密码的加载方式：`SecretStr`，环境变量优先，可以关闭 `.env` |
| 连库、启动校验 | `human.store.db.connect`、`human.startup.check`、`human.startup.character_state`（用来拿到 `character_id`） |
| 写事件 | `human.store.events.append_event`；新的事件类型加在 `human.core.events.EventType` 里 |
| 时间、等待、并发 | `human.core.clock`，规则见 4.1 |
| 随机数 | `human.core.rng.Rng` 的独立子流，退避抖动用 `rng.stream("llm.backoff")` |
| 编号 | `human.core.ids` 的 `new_id`、`new_trace_id`、`new_span_id` |
| 错误 | 继承 `human.core.errors.HumanError` |
| 迁移 | `human.store.migrate`，新增 `0002_*.sql` |
| 测试库 | `tests/conftest.py` 的 `database_factory` 等夹具 |

### 4.1 时钟与并发（硬性）

这一层是第一个按 M0 时钟约定写的业务模块，约定见架构 3.1 和 `.codex/AGENTS.md`。

- **不直接用 asyncio**：不要直接用 asyncio 的任务、等待和同步原语，ruff 的 TID251 会拦下。具体替代如下：
  - 全局并发名额：`clock.semaphore(max_concurrency)`；
  - 截止时间：`clock.timeout_at(绝对截止时刻)`；
  - 退避等待：`clock.sleep_until(...)`；
  - 需要后台任务时：`clock.spawn(...)`。
- **谁来调用**：`llm.call` 由参与者调用。在 SimClock 下，测试用 `clock.spawn` 包一层；RealClock 下普通 asyncio 任务就可以调用。
- **顺序**：每次请求按下面的顺序走：
  1. 拿到名额；
  2. 在 `clock.no_park("llm ledger")` 里用一个短事务完成预算判断，并写入在途记录；
  3. 发出 HTTP 请求，这时不持有任何数据库连接；
  4. 在 `no_park` 里用短事务写入终态；
  5. 归还名额。

  退避等待期间不占名额。**不要在等待点上持有数据库连接或事务。**
- **截止时间**：
  - 一次 `call` 从开始就进入 `clock.timeout_at(开始时刻 + deadline_seconds)`，排队、重试、退避共用这一个截止时刻。
  - 截止触发时：在途记录标为 `timeout`，名额归还，抛 `DeadlineExceeded`。
  - 外部取消要原样传出 `CancelledError`，在途记录标为 `abandoned`，名额归还。
  - 这些收尾写库要放在 `finally` 里，保证执行。
- **真实 I/O 的时限**：HTTP 客户端用 `request_timeout_seconds` 作为真实时间的超时；记账语句设 `statement_timeout`。看门狗不能代替这两个时限。
- **连接池**：记账用自己的 `psycopg_pool.AsyncConnectionPool`，不和调用方共用连接。连接池由调用层在 `close()` 时关闭。

### 4.2 配置 `config/llm.toml`

所有环境共用这一个文件。环境配置里可以用顶层字段 `llm_config` 指定别的文件，路径相对于环境配置所在的目录；不写时默认用同目录下的 `llm.toml`。

```toml
[provider]
base_url = "https://amr-link.open-design.ai/v1"
max_concurrency = 3
request_timeout_seconds = 60

[retry]
max_gateway_retries = 2
backoff_base_seconds = 1
backoff_max_seconds = 20

[circuit]
failure_threshold = 5
cooldown_seconds = 60
cooldown_max_seconds = 600

[budget]            # 单位：人民币；不写就是不限
# daily_soft =
# daily_hard =
# monthly_soft =
# monthly_hard =

[payloads]
retain_days = 30

[models."deepseek-v4.1-flash"]
vendor = "deepseek"          # 决定采样参数的合法范围
input_per_mtok = 1.0         # 官方直连价，元 / 百万 token，用于估算
cached_input_per_mtok = 0.02
output_per_mtok = 4.0
max_output_tokens = 131072
supports_images = true

[routes.chat]
model = "deepseek-v4.1-flash"
reasoning_effort = "none"
fallback = { model = "glm-5.3-flash", reasoning_effort = "none" }
max_tokens = 1024
deadline_seconds = 90
# soft_limit_model =         # 软上限时换用的模型；聊天路由不换
# temperature = { deepseek = 1.0, glm = 0.8 }
# daily_soft =               # 路由级上限，可选
# daily_hard =
```

**模型表**写入 6 个模型：`deepseek-v4-flash`、`deepseek-v4.1-flash`、`deepseek-v4.1-flash-eco`、`glm-5.3-flash`、`glm-5.3-flashx`、`glm-5.2`。价格和输出上限取自[模型接入事实](../../research/2026-11-26-model-api-facts.md)，DeepSeek 用空闲时段的价格。

**路由初始值**：

| 路由 | 用途 | 主模型 / 备用 | reasoning_effort | max_tokens | 截止 |
|---|---|---|---|---|---|
| `chat` | 聊天回合、主动开口 | deepseek-v4.1-flash / glm-5.3-flash | none | 1024 | 90 秒 |
| `group_filter` | 群聊快筛 | 同上 | none | 256 | 30 秒 |
| `offense_check` | 冒犯识别 | 同上 | none | 256 | 30 秒 |
| `schedule` | 排日程、导演 | 同上 | low | 4096 | 180 秒 |
| `consolidate` | 睡前整理 | 同上 | low | 4096 | 180 秒 |
| `digest` | 聊后提炼 | 同上 | none | 2048 | 120 秒 |
| `life_detail` | 想细、写实际经过 | 同上 | none | 1024 | 60 秒 |
| `browse` | 刷手机 | 同上 | none | 1024 | 60 秒 |
| `vision` | 看图 | 同上 | none | 512 | 60 秒 |

- 主模型和备用模型**各写各的** `reasoning_effort`，因为两家能接受的取值可能不同。
- 每一种"模型 + reasoning_effort"组合都要在 live 测试里验证。某个模型不接受某个取值时，改成它接受的最低值，并在汇报里写明。

**校验**：加载时不满足就报 `ConfigError`。

- 禁止未知字段；
- 路由引用的模型必须在模型表里；
- `temperature` 按厂商检查范围：DeepSeek 0–2，GLM 0–1；
- `vision` 路由的主模型和备用模型都必须 `supports_images`；
- 上限必须 ≥ 0；软上限和硬上限都写了时，软上限 ≤ 硬上限；
- `max_tokens` 不能超过模型的 `max_output_tokens`。

**密钥**：

- `OPENDESIGN_API_KEY` 用 `SecretStr` 保存，加载规则和数据库密码相同：真实环境变量优先，其次 `.env`；单元测试关闭 `.env`。
- 只有创建真实的调用方时才读取。假模型和回放都不需要它。
- 不能出现在 `repr`、日志、报错、调用记录、录制文件和命令输出里。

### 4.3 调用接口

```python
result = await llm.call(
    route="chat",
    messages=[...],        # system / user / assistant；内容可以是文字，或文字加图片
    output=ChatTurnOutput, # Pydantic 模型，必须带 JSON 样例
    trace_id=...,          # 可以省略，省略就新建
)
result.output              # ChatTurnOutput 实例
result.model               # 实际用的模型
result.call_ids            # 这次调用产生的全部调用记录
result.soft_limited        # 是否处于软上限
```

- 世界时间一律从 `Clock` 取。
- **JSON 样例**：
  - 输出模型在 `model_config` 的 `json_schema_extra["example"]` 里给出样例；
  - 调用层把"只输出一个 JSON 对象"的要求和这个样例加到 system 消息末尾。DeepSeek 要求提示词里出现 "json" 这个词；
  - 输出模型没有样例时，调用直接报编程错误。
- **失败**：抛 `LLMFailure` 的子类，调用方据此决定业务兜底：
  - `BudgetExceeded`：超过硬上限；
  - `CircuitOpen`：熔断已打开；
  - `DeadlineExceeded`：超过截止时间；
  - `LLMAuthError`：key 失效；
  - `LLMUnavailable`：所有尝试都失败了。

### 4.4 失败处理链

按下面的顺序处理：

1. **预算闸门**（4.6）。
2. **熔断**（4.5）。
3. **调用主模型**。网关类错误（连不上、超时、5xx、429）按退避重试，最多重试 `max_gateway_retries` 次；429 带 `Retry-After` 时，按它给的时间等。
4. **校验**：先解析 JSON，再做 Pydantic 校验。空白内容也算不合格。不合格时，把模型的原输出和错误说明一起发回去，让它修一次。
5. **截断**（`finish_reason = "length"`）：把 `max_tokens` 翻倍重试一次，但不超过模型的上限。
6. 还不行，就**换备用模型**，从第 3 步重新走一遍。备用模型也失败后，不再换。
7. 全部失败，抛 `LLMUnavailable`。

特殊情况：

- **400、404**（参数错、模型名错）：不重试同一个模型，直接换备用。
- **401、403**：不重试，也不换备用，因为 key 失效时所有模型都会失败。立即打开熔断，记一条事件，抛 `LLMAuthError`。
- **退避**：指数退避加随机抖动。随机数用 `Rng` 的独立子流，等待用 `Clock`，所以沙盒测试里瞬间完成。

### 4.5 熔断

整个 OpenDesign 网关共用一个熔断器。

- 连续 `failure_threshold` 次网关类失败，熔断打开。打开期间，所有调用立即抛 `CircuitOpen`，不发请求。
- 过了冷却时间，只放行一个试探请求：成功就关闭熔断；失败就再次打开，冷却时间翻倍，但不超过 `cooldown_max_seconds`。
- 校验不合格、截断，不算网关失败。
- 状态变化时写事件 `llm.circuit_opened`、`llm.circuit_closed`，payload 带上原因和连续失败次数。
- 状态只保存在内存里，重启后从关闭状态开始。

### 4.6 预算闸门

- **上限**：全局可以设按天、按月的软上限和硬上限；每个路由可以另设按天的软上限和硬上限。单位是人民币，默认全部不设。
- **时段**：按调用记录的 `world_time` 划分北京时间的自然日、自然月。在真实时钟的环境里，`world_time` 就是真实时间。
- **已花** = 时段内已结束调用的花费 + 在途调用的预留额 + `abandoned` 调用的预留额（这些调用可能已经扣费）。
- **预估**：每次请求前先预估花费。输入 token 按字符数保守估计：中文每个字算 1 个 token，其他字符每 3 个算 1 个；再加上 `max_tokens` × 输出单价。预估额写进在途记录，作为预留额。
- **原子性**：判断和写入在途记录必须原子完成，用 advisory 事务锁，避免并发请求一起越过上限。
- **超过硬上限**：不发请求，抛 `BudgetExceeded`。
- **超过软上限**：聊天路由照常；其他路由如果配置了 `soft_limit_model`，就换用它。结果上标记 `soft_limited`。
- **事件**：首次进入软上限、首次进入硬上限、回落到上限以下时，各记一条（`llm.budget_soft`、`llm.budget_hard`、`llm.budget_cleared`）。同一状态不重复记。
- 提供 `budget_state()`，供以后的业务查询：是否处于软上限、是否处于硬上限、各时段已经花了多少。

### 4.7 记账

**迁移 `0002`**，补充 `llm_calls` 表：

- 新增列：`reserved_cost numeric(12,6)`、`finish_reason text`、`cost_source text`（取值 `platform` 或 `estimate`）；
- `status` 增加取值 `abandoned`；
- `started_at` 默认 `now()`。

**流程**：

- 每一次实际发出的请求都对应一条记录。`attempt` 递增，`fallback_of` 指向这次 `call` 的第一条记录。
- 请求前插入一条 `in_flight` 记录，写入：预留额、世界时间、trace/span、路由、模型、reasoning_effort、attempt、fallback_of。
- 返回后，把同一条记录更新为终态，写入 token、花费、耗时、finish_reason，以及 `finished_at = now()`。
- **花费**：
  - usage 里有平台扣费字段就用它，`cost_source = platform`；否则按价格表计算，`cost_source = estimate`；
  - 计算方式：(输入 − 缓存命中) × 输入价 + 缓存命中 × 缓存价 + 输出 × 输出价；
  - 思考 token 已经包含在输出里时，不要重复计算。
- **完整请求和回复**写进 `llm_call_payloads`，`retain_until = now() + retain_days`（真实时间）：
  - 不存 API key 和请求头；
  - 图片不存原图，只存 sha256 和字节数。原图以后由表情包相册保存。
- **记账和业务事务分开**：记账用自己的连接和事务，不进入调用方的业务事务。业务事务回滚了，钱也已经花了。
- **崩溃留下的在途记录**：创建调用层时，把超过最长截止时间仍是 `in_flight` 的记录标为 `abandoned`。
- **`humanctl llm purge`**：删除过期的完整输入输出。

**事件**：熔断和预算的事件都要带 `character_id`。调用层创建时，用 `startup.character_state` 取得它。

### 4.8 调用方（Provider）

- **`OpenDesignProvider`**：
  - 请求带 `model`、`messages`、`response_format={"type": "json_object"}`、`reasoning_effort`、`max_tokens`；`temperature` 只在配置了时才带。
  - 从回复里解析 content、finish_reason 和 usage。usage 要解析：
    - `prompt_tokens`、`completion_tokens`；
    - 缓存命中：`prompt_tokens_details.cached_tokens` 或 `cached_read_tokens`，两种都认；
    - 思考 token：`completion_tokens_details.reasoning_tokens`；
    - 平台扣费字段（有就取）。
  - 把 SDK 的异常映射成本层的错误分类。
- **`FakeProvider`**：按测试脚本返回内容、finish_reason、usage、延迟或错误。延迟用 `Clock`。
- **录制和回放**：
  - 用规范化请求的 sha256 作为键。规范化请求包括 model、messages、response_format、reasoning_effort、max_tokens、temperature；
  - 录制文件放在 `tests/cassettes/`，JSON 格式，只存请求体和回复，不存请求头；
  - 回放时找不到对应的记录就抛 `CassetteMiss`，**绝不联网**。

### 4.9 向量接口

- `Embedder` 协议：`embed(texts) -> list[list[float]]`，维度来自配置（1024）。
- `FakeEmbedder`：结果固定（按文本哈希生成），向量做归一化。
- 本地真实模型在 M4 做。

### 4.10 命令

- `ping` 和 `bench` 只能在真实时钟的环境里运行，也就是排练、QQ 验收、正式。在沙盒里直接拒绝，提示改用排练库。
- 调用层在启动校验（`startup.check`）通过后才创建，命令结束时关闭（`close()`），和其他命令一样。

- **`humanctl llm ping --route <路由> [--model <模型>]`**：
  - 真实调用一次。提示词很短，要求返回 `{"reply": "..."}`；
  - 打印：实际模型、耗时、token（输入、缓存命中、输出、思考）、finish_reason、解析出的回复、估算花费；
  - 记账写进当前环境的库。
- **`humanctl llm bench --route <路由> [--model <模型>] --calls N --concurrency C --prefix-file <文件> --prefix-chars M --allow-spend`**：
  - N ≤ 100，C ≤ 3。不带 `--allow-spend` 就拒绝执行；
  - 每次请求的内容 = 一段固定的长前缀 + 一小段变化的结尾；
  - 打印：
    - 耗时的 P50、P95、最大值；
    - 按类型统计的错误数；
    - 平均输入、缓存命中、输出 token；
    - 第一次之后各次的缓存命中比例；
    - 估算总花费。
- **`humanctl llm purge`**：删除过期的完整输入输出。

## 5. 测试

只写能区分对错的行为测试。

**SimClock 下的测试写法**：

1. 驱动方先 `await clock.advance(timedelta(0))`；
2. 再 `handle = clock.spawn(llm.call(...), name=...)`；
3. `await clock.advance(...)`；
4. 用 `handle.result()` 取结果；
5. 最后 `await clock.close()`。

### 单元测试

使用假模型、`MockTransport` 或纯逻辑。

- **路由**：路由对应的模型、备用模型和参数；软上限只让非聊天路由换模型。
- **请求和解析**（`MockTransport`）：
  - 请求体里有 model、`json_object`、reasoning_effort、max_tokens；没配置 temperature 时，请求里不带；
  - 两种缓存字段名都能解析；思考 token 能解析；
  - 错误分类：429（带 Retry-After）、500、连接失败、超时、400、401。
- **失败链**：
  - JSON 不合格 → 修一次 → 成功；
  - 两次不合格 → 备用模型成功；
  - 空白内容按不合格处理；
  - 截断 → max_tokens 翻倍重试；
  - 全部失败 → `LLMUnavailable`；
  - 400 → 直接换备用；
  - 401 → `LLMAuthError`，熔断打开，不换备用。
- **截止时间**（SimClock + 假模型延迟）：
  - 模型太慢时，在截止时刻（模拟时间）抛 `DeadlineExceeded`；
  - 退避等待也计入截止时间；
  - 截止后名额归还，排在后面的调用能继续。
- **熔断**：
  - 连续失败达到阈值 → 熔断打开 → 之后的调用不发请求；
  - 冷却后放行试探：成功就关闭；失败就再次打开，冷却时间翻倍；
  - 校验失败不计入失败次数；
  - 每次状态变化只记一条事件。
- **并发上限**（SimClock）：
  - 同时 `spawn` 5 个调用，假模型各延迟 10 秒（模拟时间）；
  - 同一时刻最多 3 个在途；
  - 前 3 个在第 10 秒完成，后 2 个在第 20 秒完成；
  - 看门狗不报错。
- **录制和回放**：
  - 用假模型录制，再回放，结果相同；
  - 回放找不到记录时抛 `CassetteMiss`，并且没有发出任何请求（`MockTransport` 一被调用，测试就失败）；
  - live 测试录下的真实回复能正常解析。
- **结构化输出**：没有样例的输出模型被拒绝。
- **密钥**：API key 不出现在 `repr`、报错、记账内容、录制文件和命令输出里。

### 数据库测试

- **记账**：
  - 记录从 `in_flight` 变成 `ok`，token、花费、耗时、finish_reason 都写上；
  - 完整输入输出的保留期约为 30 天；
  - 业务事务回滚后，调用记录仍在；
  - 崩溃留下的在途记录被标为 `abandoned`。
- **预算**：
  - 达到软上限 → 非聊天路由换模型，聊天路由不换；
  - 达到硬上限 → 抛 `BudgetExceeded`，没有发出请求；
  - 在途调用的预留额计入：一个慢调用还没返回时，第二个调用能看到它占用的额度；
  - **原子性**：同时 `spawn` N 个调用，硬上限只够 k 个 → 恰好发出 k 个；
  - 时段按北京时间划分：模拟时间 23:59 和第二天 00:01 的调用分属两天；
  - 状态变化的事件不重复。
- **RealClock 截止打断真实请求**：
  - 用 RealClock 设一个很短的截止，`MockTransport` 的处理函数里用真实的异步等待模拟一个慢请求；
  - 截止后：在途记录标为 `timeout`；名额归还；记账连接还回连接池（检查池的统计）；没有遗留未结束的事务。
- **SimClock 下的连接池**：记账连接池的后台 worker 不挡推进；一次调用的查询、提交和下一次等待都按时发生。

### 真模型测试

位置 `tests/live/`，用 `make test-live` 运行，花费约几分钱。

- 配置里出现的每一种"模型 + reasoning_effort"组合，各调一次，返回结果能解析；
- `deepseek-v4.1-flash` 设 `reasoning_effort: none` 时，没有思考 token；
- `max_tokens = 5` 时，`finish_reason` 为 `length`。这一条直接调用 Provider，不经过失败链，用来验证经 OpenDesign 调用时 max_tokens 真的生效；
- 录下 `tests/cassettes/live_smoke.json` 并提交，供回放测试使用。

## 6. 完成标准

以下全部在本机跑过并通过：

1. `make install && make lint`。
2. `make test-fast`。
3. `make db-up && make test`。
4. 两个开发库执行新迁移：`uv run humanctl db migrate --config config/sandbox.toml` 和 `--config config/rehearsal.toml`。
5. `make test-live` 跑一次。
6. 在**排练库**上运行 `uv run humanctl --config config/rehearsal.toml llm ping --route chat --model <模型>`，4 个候选模型（`deepseek-v4-flash`、`deepseek-v4.1-flash`、`glm-5.3-flash`、`glm-5.2`）全部成功。在汇报里列出各自的耗时和 token。
7. **不要运行 `bench`**，由 Claude 来跑。

## 7. 约束（硬性）

- **`.env`**：里面有模型平台的 key。不要读取、打印、`cat`、`grep` 或解析它；也不要跑 `env`、`printenv`、`docker compose config` 这类会输出变量值的命令。key 由代码自己从 `.env` 读取，不能出现在任何输出里。
- **真实调用模型的次数**：只允许 `make test-live` 跑一次，加上第 6 节的 4 次 `ping`。为修复失败而重跑，最多 3 轮。不要循环调用，不要跑 `bench`。
- **网络**：除了安装依赖，只访问 OpenDesign 的接口地址。
- **数据安全**：
  - 不删除任何非测试库、账号或数据卷；
  - 不跑 `docker compose down -v` 和 `docker volume rm`；
  - 不动和本项目无关的 Docker 容器。
- **git**：
  - 只在 `m1-llm` 上提交，按路径暂存，不用 `git add -A` 或 `git add .`；
  - 绝不暂存 `.env` 和 `.claude/settings.json`；
  - 不 push，不切分支，不 stash、reset、rebase，不修改已有的提交。
- **系统**：不装系统级软件。Python 依赖只装进项目的 `.venv`。
- 如果你在内部把任务分给子代理，把这一节原样交给它们。整体结果由你负责。

## 8. 执行规则

1. 这是新功能，动手前不用先跑一遍基线测试。
2. 编码途中可以随时跑 ruff、mypy 这类秒级检查。不要每改一处就跑全部测试。
3. 按逻辑步骤提交，例如"配置与模型表""调用方与录制回放""失败链与熔断""记账与预算""命令"。每次提交前，跑和这一步相关的测试，确认通过。提交信息沿用 `类型: 中文简述`。
4. 全部写完后，按第 6 节跑完成标准。某一项失败就修，修完重跑同一条命令，最多 3 轮；还是失败，就停下来汇报。
5. 不要删除、跳过或放宽测试来让它通过。
6. 判断某个失败和本次改动无关时，不要 stash 或回滚。在汇报里写明失败的用例和判断的理由。
7. 需要改动第 3 节允许范围以外的文件，或者发现本说明和实际情况冲突（比如时钟接口不够用），停下来汇报原因，不要自行扩大范围。

## 9. 汇报（30 行以内）

1. 提交列表。
2. 主要文件和各自的作用。
3. 偏离本说明的地方及理由。
4. 实际跑过的命令，以及各自通过和失败的数量。
5. live 测试的实测发现：
   - 各模型接受的 reasoning_effort 取值；
   - usage 里实际出现的字段；
   - 有没有平台扣费字段；
   - 4 次 ping 的耗时和 token。
6. 遗留问题、需要 Claude 决定的事。
