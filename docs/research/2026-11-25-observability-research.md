# 观察台与监控：开源平台调研和改造评估

- 日期：2026-11-25
- 背景：PRD 第 6 节对观察台提出了几类需求：调用追踪、花费、领域视图、后台访谈、出戏标注、回放，以及健康监控。按照用户的决定，一期先调研有没有能直接拿来用的开源平台，并评估改造成本。成本太高就一期不做，花费先在 API 平台上看，但架构必须为以后接入留好口子。
- **后续决定（2026-11-26）**：一期不做告警（PRD v0.4 起）。下文中"一期接 Uptime Kuma 做心跳和告警"的建议已被替代，以 PRD 和技术架构为准。
- 可信度：调研时网页搜索不可用，资料来自 GitHub 页面、官方文档和 ungh.cc，star 数和最近推送时间取自 2026-11-25。标【未核实】的内容需要后续确认。

---

## 1. 结论

1. **没有一个开源平台能整体满足观察台的需求。** 现成平台只覆盖两块："模型调用追踪和花费"，以及"标注、数据集、回放"的一半。最核心的三块，也就是"她为什么这么说"的决策链、关系面板和记忆编辑、后台访谈，没有任何平台能直接用，改造也只能做出一半。
2. **一期不建观察台，花 3–4 人日把底子打好：**
   - 模型调用按 OpenTelemetry GenAI 规范埋点，没有后端时可以不导出任何数据；
   - Postgres 里建两张表：`domain_events`（领域事件）和 `decision_records`（决策记录）；
   - 用 Uptime Kuma 做心跳和告警，支持推送到 QQ、企业微信和邮件。
   - 一期排查问题直接用 SQL 查这两张表，花费在 API 平台控制台上看。
3. **以后分步接入：**
   - 二期接 Arize Phoenix 看调用追踪。它是单容器部署，能复用现有的 Postgres，成本 1.5–2.5 天。
   - 用 Promptfoo 做"她还是她"的回归测试。
   - 三期用 NiceGUI 自建领域观察台，约 10–15 天。系统健康和花费曲线交给 Grafana 读 Postgres，不重复造。

## 2. 平台速览

| 平台 | 许可证 | 部署重量 | 和我们的关系 | 结论 |
|---|---|---|---|---|
| **Arize Phoenix**（12.4k） | ELv2，内部自用不受限 | 单容器，可用 SQLite 或我们已有的 PG | 调用追踪、会话、数据集、实验、Playground | **二期首选** |
| **Langfuse**（37.8k） | MIT（`ee` 目录除外） | 重：PG + Redis + ClickHouse + S3，建议 16GB 内存 | 功能最全，标注队列、Prompt 版本管理、实验都有 | 需要标注队列时的备选 |
| **Promptfoo**（27.6k） | MIT（已归 OpenAI，承诺继续开源） | 命令行加本地网页 | 场景级 A/B，多模型并排比较，可放进 CI | **回归测试首选** |
| DeepEval（19.7k） | Apache-2.0【未核实】 | Python 库 | pytest 风格，能写"人设一致性"这类自定义指标 | 可与 Promptfoo 二选一 |
| **Uptime Kuma**（94.8k） | MIT | 单容器，很轻 | 心跳监控，通知渠道支持 OneBot（QQ）、企业微信、飞书、邮件、Webhook | **一期就用** |
| Grafana + PG 数据源（78k） | AGPL【未核实】 | 中等 | 花费面板、健康曲线、告警；只读 | 三期配合使用 |
| **NiceGUI**（16k） | MIT | 一个 Python 进程 | 基于 asyncio 和 FastAPI，能直接复用项目代码和数据库连接 | **三期自建观察台用** |
| Comet Opik | Apache-2.0 | 很重：MySQL、Redis、ClickHouse、ZooKeeper、MinIO | 评估功能全 | 不采用 |
| Helicone | Apache-2.0 | 重 | 偏代理网关，和我们自写的路由重复 | 不采用 |
| Laminar / OpenLIT / MLflow | Apache-2.0 | 中到重 | 调用追踪，各有特点 | 备选 |
| Appsmith（41.3k） | Apache-2.0 | 单容器 | 能直接对 PG 做增删改查表单，但审计要自己写 | 不优先 |
| ToolJet / Budibase / NocoDB | AGPL / GPL / 非 OSI 许可 | — | 审计在付费版，或许可证不合适 | 不采用 |
| Lunary / Weave / Langtrace / AgentOps | — | — | 仓库 404、不是真开源，或者活跃度下降 | 排除 |

## 3. 需求和工具对照

| 需求 | 现成平台能做到什么 | 结论 |
|---|---|---|
| 模型调用追踪、延迟、错误 | Phoenix、Langfuse 都能完整覆盖 | 二期接入 |
| 按用途统计花费、预算告警 | Grafana 读 PG 最直接；Phoenix、Langfuse 能按标签过滤 | 一期看 API 平台；以后用 Grafana |
| 她的一天（时间线） | Grafana 能画状态时间线和曲线，但体验一般 | 自建 |
| "她为什么这么说" | 追踪平台只能看到模型的输入输出，看不到"感知 → 回忆 → 候选 → 选择 → 原因"这条链 | **自建** |
| 关系面板 | 没有平台支持 | **自建** |
| 记忆浏览和修正（要留痕） | Grafana 只读；Appsmith 能改，但审计要自己做 | **自建** |
| 运营干预（注入事件、调参） | 没有平台支持 | **自建**，核心层提供接口 |
| 后台访谈 | Playground 读不到她的真实状态 | **自建**，核心层需要支持"只读、不留记忆"模式 |
| 出戏标注、数据集 | Langfuse 的标注队列完整覆盖 | 自建更自然（和领域事件直接关联），也可以导出到 Langfuse |
| 回放和 A/B | Promptfoo 能做场景级对比，但需要我们提供"场景运行器" | Promptfoo 加自写运行器 |
| 健康和告警 | Uptime Kuma 完整覆盖，并能推送到 QQ | **一期就用** |
| 总开关（正常 / 只收不发 / 暂停） | 没有平台支持 | 核心层实现；一期先用命令行或配置项 |

## 4. 成本估算（人日，粗略）

| 方案 | 工作量 | 说明 |
|---|---|---|
| **一期：埋点 + 两张事件表 + Uptime Kuma** | **3–4** | 两张事件表本来就是核心设计的一部分 |
| 接 Phoenix | 1.5–2.5 | 部署，再对齐属性和标签 |
| 接 Langfuse | 3–5 | 还要长期维护 ClickHouse |
| Grafana / Metabase 做领域视图 | 4–7 | 只读，记忆编辑和干预做不了 |
| 自建 NiceGUI 观察台 MVP | 10–15 | 时间线、决策解释、关系、记忆、干预、开关 |
| 后台访谈（核心层） | 2–4 | 只读快照 + 不写记忆的会话模式 + 防污染测试 |
| 出戏标注 + 数据集导出 | 3–4 | 用 Langfuse 的话约 1–2 天 |
| 回放和 A/B（Promptfoo + 场景运行器） | 4–6 | 难点在核心层能不能用快照重放决策 |

**判断：** 观察台真正有价值的部分只能自建（10–15 天），一期不做。一期只花 3–4 天打底子，以后接哪个平台都不用返工。

## 5. 为以后接入必须现在做好的架构要求

1. **用一个追踪 id 串起所有事情。** 每次"过日子"、每条进来的消息，都生成一个根追踪，例如 `life_tick`、`chat_turn`、`reflect`、`browse`。领域事件和决策记录都存 `trace_id`，这样任何平台的调用追踪都能和她的行为互相跳转。
2. **模型调用按 OTel GenAI 规范埋点。** 字段包括 `gen_ai.operation.name`、`gen_ai.provider.name`、`gen_ai.request.model`、`gen_ai.usage.input_tokens/output_tokens` 等。这套规范还在 Development 状态，所以只在路由层这一个地方生成。
3. **自定义属性统一加前缀。** 例如 `app.route`、`app.person_id`、`app.persona_version`、`app.prompt_version`。会话 id 同时写 `session.id`，以便兼容各个平台。
4. **聊天内容默认不放进追踪数据。** 内容存在自己的 PG 里，追踪数据里只放引用 id，避免隐私流到第三方。
5. **领域事件表只追加、不修改。** 字段包括 `id、真实时间、她的世界时间、类型、发起者、涉及的人、内容(jsonb)、trace_id、起因事件 id、结构版本`。记忆修正和运营干预也作为事件写入，审计记录就直接来自这张表。
6. **决策记录要能重放。** 存下当时的完整输入快照，包括感知、检索到的记忆、心情、参数版本、提示词版本和模型。回放、A/B 和"她还是她"的检查都依赖它。
7. **控制和观察分开。** 开关、注入事件、调参都做成核心层的内部命令，命令本身也作为事件记录。观察台只是调用方，以后换什么界面，核心都不用改。
8. **健康指标用标准格式输出。** QQ 连接、模型服务错误率、风控计数、开关状态都用 OTel metrics 或 Prometheus 格式，再加一个心跳推送。

## 来源

- Phoenix https://github.com/Arize-ai/phoenix ，https://arize.com/docs/phoenix/self-hosting
- Langfuse https://github.com/langfuse/langfuse ，https://langfuse.com/self-hosting ，https://langfuse.com/integrations/native/opentelemetry
- Promptfoo https://github.com/promptfoo/promptfoo
- Uptime Kuma https://github.com/louislam/uptime-kuma （通知渠道见 `server/notification-providers/`）
- Opik https://github.com/comet-ml/opik ，Helicone https://github.com/Helicone/helicone ，Laminar https://github.com/lmnr-ai/lmnr ，OpenLIT https://github.com/openlit/openlit
- Grafana https://github.com/grafana/docker-otel-lgtm ，Metabase https://github.com/metabase/metabase ，Appsmith https://github.com/appsmithorg/appsmith
- OTel GenAI 规范 https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/client-inference.md
