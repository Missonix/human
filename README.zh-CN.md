# human（姜海怡的生活模拟）

[English](README.md) | **简体中文**

面向日常聊天场景的拟人生活模拟与对话系统：包含三层多角色拟人基座、持续演化的世界模拟、PostgreSQL + pgvector 长期记忆与全路径隐私隔离、真实演化的社交关系与三维情绪节奏，以及基于确定性模拟时钟的全链路测试。

- **当前最新版本**：`v0.4.0`（已完成 M0–M5 里程碑）
- **历史版本**：`v0.3.0`（M4 长期记忆与全路径隐私隔离）· `v0.2.0`（M3 她的世界与多角色三层拟人基座）· `v0.1.0`（M0–M2 地基、AI 调用层、私聊链路、约定与闹钟、说话分寸盲评定案与轻量群聊验证）

## 核心特性（`v0.4.0`）

- **真实演化的社交关系、感情专一、即时冒犯与三维心情节奏（M5）**：
  - 单一迁移（`0008_social.sql`）落地统一用户与 NPC 关系卡（`[social]` 强校验配置）、9 阶段缓冲迟滞状态机、聊天/Digest 共享的 16 类合法信号词表、同类讨好递减、相对背叛前上限的 30 天信任恢复保护、按历史习惯频率无追扣增量的冷落结算与忙碌报备豁免，以及北京时间因果追溯（`humanctl relationship show/explain/cancel-unfriend`）
  - 感情专一硬规则：PostgreSQL 部分唯一索引（`relationships_one_romantic_partner`）+ 统一角色锁序 + 三段发件拦截闸门（`process_thought_done`、`begin_send`、`CliSim.send()` 投递前防 TOCTOU）与有界重想（≤2 次）
  - 逐条私聊前置 `offense_check` 调度（毫秒级规则预筛 + `[routes.offense_check]` 语境消歧 + 确定性终局兜底）、好友互损 `banter` 零扣分、绑定确认送达分条的两阶段拉黑封口（保留在途 `reconcile` 对账）与可撤回延迟删好友
  - 三维心情（开心/低落、放松/烦躁、精力高/低）随身体状态、世界事件、关系信号与昼夜节律动态回弹，同时驱动说话语气、看手机间隔与**实际拆条回复数量预算**（安全收紧多余尾条并保护全部已绑定分条）；叠加受众校验的主动念头与首发事务原子占额
- **长期记忆、本地 `bge-m3` 向量检索与动态演化（M4）**：
  - 单一迁移（`0007_memory.sql`）落地 pgvector 1024 维经历、纯追加双时态事实、自我叙事、分受众人物档案与双版印象、分阶段口径资源（`disclosures.yaml`）与受控词库/人物演化（`[memory_evolution]`）
  - 混合检索融合本地量化 `Xenova/bge-m3` ONNX 向量（可选 `[embed]` 依赖组 `fastembed`，锁定 SHA-256 与不可变每库嵌入指纹）、`rjieba` 中文分词、人物/时间线索、多条连发入站批量向量融合与 UTF-8 字节硬限上下文装配
  - 独立 `memory_jobs` 状态机（前台优先的聊后提炼 Digest、睡前整理 Consolidate 与异步向量补录）与 `world_progress_at` 解耦，支持幂等遗忘衰减/重要加深及全链路北京时间（`+08:00`）对齐
  - 覆盖私聊与最小模拟群的全路径隐私隔离（按时刻冻结受众快照、`CliSim.send()` 事务内零空窗投递核验、私事日程块按受众脱敏），以及 9 态 `promise`/`care` 生命周期与跨会话空白背景一致性守卫
- **多角色三层拟人基座与持续世界模拟（M3）**：
  1. 通用拟人聊天底线（`src/human/characters/_base/chat_manner.yaml`）
  2. 可随 wheel 打包的角色专属 YAML 包（`src/human/characters/jiang-haiyi/`，经 `importlib.resources` 加载）
  3. 参数化私聊/群聊思维引擎，姜海怡固定系统前缀跨日逐字节锁定以命中前缀缓存
  - 身体状态机、醒来日日程模型、导演事件上下限与冷静缓冲、5 条故事线、NPC、Open-Meteo 天气与 RSSHub 信息流（`SIM` 严格离线隔离）、无锁并发“先想细再回答”、崩溃原子恢复、按现实日期建库（`--as-of`）、`humanctl world init`、`humanctl memory init` 与 `humanctl timeline`

## 本地运行

准备 `uv` 管理的 CPython 3.12、Docker 和本机的 `pgvector/pgvector:0.8.2-pg16` 镜像。按 `.env.example` 为本地 `.env` 设置 PostgreSQL 管理员、沙盒和排练账号的密码。调用真模型还需要设置 `OPENDESIGN_API_KEY`。

```sh
make install
# 可选：安装本地 ONNX bge-m3 向量嵌入支持
uv sync --extra embed
make db-up
uv run humanctl db create --config config/sandbox.toml
uv run humanctl status
```

用 `make db-down` 停库并保留数据卷。用 `--config` 或 `HUMAN_CONFIG` 选择环境，默认使用沙盒。

### 按日期建库、存量升级与时间线

```sh
# 按指定北京时间创建并快进沙盒库
uv run humanctl db create --config config/sandbox.toml --as-of 2026-12-13

# 存量库执行迁移并幂等补种世界与记忆种子
uv run humanctl db migrate --config config/sandbox.toml
uv run humanctl world init --config config/sandbox.toml
uv run humanctl memory init --config config/sandbox.toml

# 严格读库查看时间线（连库失败直接报错，支持历史截点回溯）
uv run humanctl timeline --config config/sandbox.toml --date 2026-12-13

# 查看关系卡、因果追溯或撤回待执行的延迟删好友
uv run humanctl relationship show 小周 --config config/sandbox.toml
uv run humanctl relationship explain 小周 --config config/sandbox.toml
uv run humanctl relationship cancel-unfriend 小周 --config config/sandbox.toml

# 纯离线快进预览（不连接数据库）
uv run humanctl timeline --preview --date 2027-02-21 --character jiang-haiyi --seed 42
```

## 测试与质量门禁

- `make test-fast` 运行单元测试（秒级）。
- 启动数据库后，`make test` 运行单元、数据库和场景测试。数据库测试使用独立的 `human_test_` 库和账号。`make test-db-clean` 清理测试中断后的残留。
- `make lint` 运行静态检查（`ruff check`、`ruff format --check`、`mypy src/human` strict），`make fmt` 格式化代码。
- `make test-live` 会调用 OpenDesign 并产生费用，录制结果保存在 `tests/cassettes/live_smoke.json`，单元测试离线回放这份记录。

## 模型调用

`config/llm.toml` 配置路由、备用模型、价格、预算和熔断。环境配置的 `llm_config` 可指定同目录下的其他配置文件。业务通过 `human.llm.service.LLM` 提交路由、消息和带有 JSON 样例的 Pydantic 输出模型。

```sh
uv run humanctl db migrate --config config/rehearsal.toml
uv run humanctl --config config/rehearsal.toml llm ping --route chat --model deepseek-v4.1-flash
uv run humanctl --config config/rehearsal.toml llm purge
```

`ping` 发出一次请求。`bench` 使用 `--prefix-file` 和 `--prefix-chars` 指定共同前缀，最多发出 100 次请求，并发最多 3，需显式提供 `--allow-spend`。两条命令都需要真实时钟。`purge` 删除已到保留期限的请求和回复，用量账本保留。

## 私聊与盲评

沙盒默认使用假模型，模拟时间以 60 倍速运行。新库默认暂停，进入终端后用 `/mode normal` 开始聊天。每行是一条消息，也可以从管道输入。

```sh
uv run humanctl chat --config config/sandbox.toml --as 小周
```

`/time +30m`、`/time +3h`、`/time +2d` 和 `/time 2026-11-30 20:00` 可在沙盒快进。用 `/quit` 或 EOF 退出。排练库的 `humanctl run --config config/rehearsal.toml` 使用真实时钟和真模型。独立的 `humanctl mode normal|paused` 可切换对应环境的模式。

### 私聊盲评

排练库的 `humanctl blind` 通过 `--models` 接收 2–26 个不同的候选模型，通过 `--out` 指定 `var/` 下的输出目录，并要求显式提供 `--allow-spend`。可用 `--scripts` 指定要跑的脚本 ID，省略时运行全部脚本。命令生成盲评稿、版本答案和用量统计。

```sh
uv run humanctl blind --config config/rehearsal.toml \
  --models deepseek-v4-pro,kimi-k2.7-code,mimo-v2.6-flash,hy4-flash,deepseek-v4.1-flash,hy4 \
  --scripts 05-online-order,08-group-slides \
  --out var/blind/example --allow-spend
```

`humanctl blind-interactive` 在排练环境运行动态双向盲评。候选模型扮演角色，固定对手模型跟随各版本实际发出的消息开场或回应。`--peer-model` 默认 `deepseek-v4-pro`，省略 `--scripts` 会运行全部动态脚本。`--out` 必须是 `var/blind/` 下的直接子目录。

```sh
uv run humanctl blind-interactive --config config/rehearsal.toml \
  --models deepseek-v4-pro,kimi-k2.7-code,mimo-v2.6-flash,hy4-flash,deepseek-v4.1-flash,hy4 \
  --scripts i01-crush-distant,i04-lover-quarrel \
  --out var/blind/interactive-example --allow-spend
```

把 `review.html` 或 `review.md` 交给评委。HTML 支持整段读、按节拍并排和评分导出。`answers.json` 用于解盲，`statistics.json` 分别记录候选和对手的用量，并标记因对手故障中止的版本。

### 群聊盲评

`humanctl blind-group` 在排练环境运行熟人约饭群和毕业班活动群两份跨日脚本。候选模型扮演角色，固定群演模型按节拍扮演指定群友。省略 `--scripts` 会运行两份脚本，`--out` 使用 `var/blind/` 下的新批次目录。

```sh
uv run humanctl blind-group --config config/rehearsal.toml \
  --models deepseek-v4-pro,mimo-v2.6-flash,kimi-k2.7-code \
  --member-model deepseek-v4-pro --seed 42 --concurrency 2 \
  --out var/blind/group-example --allow-spend
```

公开的 `review.html` 和 `review.md` 显示群成员、引用和正式提醒，仅角色参与评分。私有的 `statistics.json` 分别记录发言率和已读不回率。`answers.json` 用于解盲。

## 目录结构

- `config/` — 存放四个环境的配置、`llm.toml` 与 `runtime.toml`。
- `src/human/` — 核心时钟/事件、角色包（`characters/`）、身体与世界领域引擎、记忆与检索领域层（`memory/`）、社交关系/心情/冒犯/主动念头领域层（`social/`）、私聊/群聊思维层、LLM 与本地 ONNX 嵌入层、单写者运行时（`world_jobs` / `memory_jobs` / `social_jobs`）、PostgreSQL 存储与迁移（`0001`–`0008`）以及 `humanctl` CLI。
- `tests/` — 按 `unit/`、`db/`、`scenario/`、`live/` 与 `fixtures/` 分层。
- `docs/` — 架构设计、产品文档、人物画像、调研与里程碑归档（`docs/archive/`）。

## 版本记录

- **`v0.4.0`**（最新）— M5 里程碑：统一用户与 NPC 社交关系纯领域引擎与持久化（`0008_social.sql`）、按习惯频率无追扣冷落与忙碌豁免、同类讨好递减、背叛相对信任上限恢复、数据库原子唯一与三段发件拦截的感情专一规则、逐条前置冒犯消歧与两阶段拉黑封口（保留在途对账与可撤回延迟删好友）、三维心情驱动看手机节奏/语气/拆条数量安全收紧、受众安全主动念头与首发占额，以及 `humanctl relationship`。
- **`v0.3.0`** — M4 里程碑：长期记忆纯领域与 PostgreSQL/pgvector 持久化（`0007_memory.sql`）、本地量化 `bge-m3` ONNX + `rjieba` 混合检索（含多条连发批量融合）、全路径隐私隔离与零空窗投递核验、独立 `memory_jobs`（Digest/Consolidate/向量补录）、9 态答应与关心生命周期、微信分阶段口径、跨会话空白背景守卫、受控动态词库与人物演化及真模型实战检测修复。
- **`v0.2.0`** — M3 里程碑：多角色三层拟人基座与角色 YAML 包、世界模拟纯领域引擎与持久化（`0006_world.sql`）、单写者运行时闹钟与世界作业闭环、封闭白名单共享锚点与拆条跨度归属、按现实日期建库、0005 升级初始化（`world init`）与 `humanctl timeline`。
- **`v0.1.0`** — M0–M2 里程碑：时钟与数据库地基、AI 调用层与账本熔断、私聊链路与约定闹钟、说话方式与分寸多模型盲评定案、轻量群聊思维层验证。
