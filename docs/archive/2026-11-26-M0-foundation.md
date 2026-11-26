# 任务说明：M0 地基

> 已归档（2026-11-26）：M0 已合并。仍然有效的结论已写进架构文档（3.1、第 13 节）和 `.codex/AGENTS.md` 的"开发约定"一节。本文件只保留来龙去脉，不再作为现行规格。

- 执行：Codex gpt-6.2-sol（Ultra）。评审：gpt-6.2 Astra。验收：Claude。
- 分支：`m0-foundation`（基于 main）。只在这个分支上提交。
- 依据：[一期开发计划 M0](../plans/2026-11-26-phase1-plan.md)、[技术架构](../architecture/overview.md) 第 1、2.1、3.1、10、11、12、13、14 节。
- 这是一次性的任务规格。M0 验收后，有效结论并入架构文档或 `AGENTS.md`，本文件归档。
- **2026-11-26 更新**：§4.3 的时钟、§4.6 的建库，以及第 5 节对应的测试，已由[时钟与建库重做](2026-11-26-M0-rework-clock-provision.md)替换，以那份说明为准。

---

## 1. 目标

仓库目前只有文档。M0 要搭出后面所有里程碑都建在上面的地基。做完以后：

1. 一条命令装好依赖，一条命令起数据库，一条命令跑测试。
2. 时钟、随机数、编号都通过统一部件取得，测试时可以快进、可以固定种子。
3. 数据库有迁移工具和第一批表。事件记录只能追加，不能修改。
4. 沙盒、排练、QQ 验收、正式四个环境各用独立的库和独立的数据库账号。库里写明自己属于哪个环境、用哪种时钟。环境或时钟和配置对不上，就拒绝启动。
5. `humanctl status` 能显示数据库是否正常、环境、时钟、她的模式、最后心跳。

没有现成代码可复用，全部新建。

## 2. 技术选型（已定，不要更换）

| 项 | 选择 |
|---|---|
| Python | 3.12，用 **uv 管理的 CPython 3.12**（本机已装好）。不要用 miniforge 的解释器。`.python-version` 写 `3.12`，并在 pyproject 的 `[tool.uv]` 里固定"只用 uv 管理的 Python" |
| 依赖管理 | uv。`pyproject.toml` 写依赖下界，提交 `uv.lock` |
| 构建与布局 | hatchling，src 布局，包名 `human`，命令行入口 `humanctl = "human.cli.main:app"` |
| 数据库驱动 | psycopg 3（`psycopg[binary,pool]`），异步接口。**不用 ORM**，手写 SQL |
| 配置 | pydantic v2 + pydantic-settings；配置文件用 TOML（标准库 `tomllib` 读取） |
| 命令行 | typer |
| 时区数据 | `tzdata`（依赖里加上，保证换机器也能用 `Asia/Shanghai`） |
| 测试 | pytest + pytest-asyncio |
| 检查 | ruff（lint + format）、mypy（`src/human` 用 strict） |
| 数据库 | Docker 镜像 `pgvector/pgvector:0.8.2-pg16`（本机已拉取） |

依赖版本用当前最新稳定版。

## 3. 范围

**允许新建或修改**：

| 路径 | 职责 |
|---|---|
| `pyproject.toml`、`uv.lock`、`.python-version` | 项目和依赖 |
| `Makefile` | 常用命令 |
| `docker-compose.yml` | 数据库服务 |
| `.env.example` | 环境变量名清单，值留空 |
| `README.md` | 中文，简短：怎么装、怎么起库、怎么跑测试、目录说明 |
| `config/*.toml` | 四个环境的配置，不含任何密钥 |
| `src/human/**` | 代码，见第 4 节 |
| `tests/**` | 测试，见第 5 节 |

**不许碰**：`docs/**`、`.claude/**`、`.codex/**`、`characters/**`、`.env`、`.gitignore`。需要改这些时，停下来在汇报里说明。

**本期不做**（不要提前写，也不要留空壳）：AI 调用层（M1）；运行时、信箱、发件箱、心跳进程（M2、M7）；人设和 YAML（M3）；记忆、关系；QQ 适配器和 LLBot（M8）；QQ 摸底（需要负责人扫码，另行安排）；观察台；告警。

## 4. 具体要求

### 4.1 目录

```
src/human/
  __init__.py
  config.py                 # 配置加载与校验
  startup.py                # 启动校验（所有命令和以后的常驻进程都走它）
  core/
    clock.py  rng.py  ids.py  events.py  errors.py  environment.py
  store/
    db.py                   # 连接、事务
    migrate.py              # 迁移工具
    events.py               # 追加事件
    provision.py            # 建环境账号和库（humanctl db create 用）
    migrations/0001_init.sql
  cli/
    main.py                 # typer 入口
config/
  sandbox.toml  rehearsal.toml  qq_acceptance.toml  production.toml
tests/
  conftest.py  unit/  db/  scenario/  live/
```

可以按需要增加文件，但不要新建本节以外的顶层目录。

### 4.2 Docker 和 Makefile

- `docker-compose.yml`：顶层 `name: human`；只有一个 `db` 服务。
  - 端口只绑本机：`127.0.0.1:55432:5432`；
  - 管理员密码：`POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:?...}`，从 `.env` 读；
  - 数据放命名卷；带 `pg_isready` 健康检查；`restart: unless-stopped`。
- `Makefile`（macOS 自带的 GNU Make 3.81 能跑）：

| 目标 | 内容 |
|---|---|
| `install` | `uv sync` |
| `db-up` | 启动 `db`，等到健康检查通过 |
| `db-down` | 停止 `db`。**绝不带 `-v`**，不删数据卷 |
| `lint` | `ruff check`、`ruff format --check`、`mypy src/human` |
| `fmt` | `ruff format`、`ruff check --fix` |
| `test-fast` | 只跑单元测试，秒级 |
| `test` | 单元 + 数据库 + 场景测试 |
| `test-live` | 只跑真模型测试。目前没有这类测试，要正常退出并提示"还没有 live 测试" |
| `test-db-clean` | 清理测试中途崩溃后残留的 `human_test_` 开头的库和账号 |

- `.env.example` 列出变量名，值留空：`OPENDESIGN_API_KEY`、`POSTGRES_PASSWORD`、`HUMAN_DB_PASSWORD_SANDBOX`、`HUMAN_DB_PASSWORD_REHEARSAL`、`HUMAN_DB_PASSWORD_QQ_ACCEPTANCE`、`HUMAN_DB_PASSWORD_PRODUCTION`。

### 4.3 core

- **`environment.py`**：`Environment`（`sandbox`、`rehearsal`、`qq_acceptance`、`production`）和 `ClockMode`（`sim`、`real`），都用 `StrEnum`。规则：沙盒只能用 `sim`，其他三个只能用 `real`。
- **`clock.py`**：
  - 常量 `TZ = ZoneInfo("Asia/Shanghai")`。
  - `Clock` 协议：`now() -> datetime`，返回带时区的时间；`async sleep_until(when)`。
  - `RealClock`：`sleep_until` 分段睡，每段最多 30 秒（测试时可调小），每段醒来重新读一次当前时间。这样电脑睡眠、系统改时间之后，最多晚一段就能发现。
  - `SimClock(start)`：
    - `advance(delta)`、`advance_to(t)` 只能往前走，往回拨抛 `ValueError`；
    - 推进时，按到期时间从早到晚唤醒等待者；唤醒某个等待者前，先把当前时间设为它的到期时间；
    - 被唤醒的任务如果又登记了一个更早的等待（仍在本次推进的终点之前），也要在同一次推进里按顺序唤醒；
    - `sleep_until` 一个已经过去的时间，立即返回。
- **`rng.py`**：`Rng(seed)`；`rng.stream(name)` 返回一个独立的 `random.Random`。子流的种子由主种子和名字经 `hashlib` 推导，不能用内置 `hash()`。同种子同名字，序列相同；从一个子流里多取数，不影响另一个子流。不给种子时用 `secrets` 生成一个，并能读出这个种子。
- **`ids.py`**：
  - `new_id() -> uuid.UUID`：UUIDv7（RFC 9562），同一进程内单调递增，同一毫秒内也是；
  - `new_trace_id()`：32 位小写十六进制，不能全为 0；
  - `new_span_id()`：16 位小写十六进制，不能全为 0；
  - 格式符合 OpenTelemetry。编号用系统时间，不用她世界的时间。
- **`events.py`**：`EventType(StrEnum)`。M0 只放 `system.db_created`、`system.migrated`，以后的里程碑往里加。
- **`errors.py`**：
  - 基类 `HumanError`；
  - `ConfigError`、`DatabaseUnavailable`、`MigrationError`；
  - 拒绝启动 `StartupRefused`，下分 `EnvironmentMismatch`、`ClockMismatch`、`QQCredentialMismatch`、`DatabaseNotInitialized`、`SuperuserNotAllowed`。每种的报错信息用中文写清原因和怎么处理。

**她世界里的时间一律从 `Clock` 取。** 在 ruff 里用 banned-api（TID251）禁止业务代码直接读系统时间：

- 禁止：`datetime.datetime.now`、`utcnow`、`today`，`datetime.date.today`，`time.time`、`time_ns`、`localtime`、`gmtime`，以及 `random` 模块的全局函数。
- 允许：`time.monotonic` 和 `time.perf_counter`，用来测耗时。
- 例外文件：`core/clock.py`、`core/ids.py`、`core/rng.py`、`tests/**`。

配好后，手动写一行违规代码验证 ruff 会报错，再删掉。在汇报里写一句验证结果即可，不要为此写测试。

### 4.4 配置

示例（`config/sandbox.toml`）：

```toml
environment = "sandbox"
character = "jiang-haiyi"

[clock]
mode = "sim"
start = "2026-11-26T08:00:00+08:00"   # 只有 sim 可以写

[random]
seed = 20261126                       # 只有 sim 可以写

[database]
host = "127.0.0.1"
port = 55432
name = "human_sandbox"
user = "human_sandbox"

[channels.qq]
enabled = false
```

- 四个配置文件都提交：库名和账号名默认都是 `human_<环境>`。`qq_acceptance` 和 `production` 也写好，但 M0 不建这两个库。
- **选哪个配置**：命令行 `--config 路径`，或环境变量 `HUMAN_CONFIG`。都没给时，用 `config/sandbox.toml`。
- **校验**（加载时就报错，`ConfigError`）：
  - 禁止未知字段；
  - 环境和时钟必须匹配：沙盒配 `sim`，其他配 `real`；
  - `clock.start` 和 `random.seed` 只允许出现在 `sim` 下；
  - `channels.qq.enabled = true` 只允许出现在 `qq_acceptance` 和 `production`，并且必须给出 `credential_dir`。
- **密码**：
  - 从环境变量 `HUMAN_DB_PASSWORD_<环境大写>` 读取，用 `SecretStr`；
  - 会读仓库根目录的 `.env`，真实环境变量优先；
  - 加载函数要能关闭读取 `.env`，单元测试必须关闭；
  - 密码不得出现在 `repr`、`str`、默认导出、日志和报错里。报错里出现连接串时，把密码遮住。

### 4.5 数据库

**迁移工具**（`store/migrate.py`）：

- 迁移文件放在 `src/human/store/migrations/NNNN_名字.sql`，用 `importlib.resources` 读取。
- 用 `schema_migrations(version, name, checksum, applied_at)` 表记录已执行的迁移。
- 每个文件在自己的事务里执行；用 advisory lock 防止两个进程同时迁移；重复执行时什么都不做。
- 已执行过的文件，如果内容被改了（checksum 不同），就报 `MigrationError`，不往下执行。

**`0001_init.sql` 的表**：

- 所有业务表都带 `character_id`。
- "她世界的时间"类字段（名字带 `world_time`，以及 `life_progress_at`）**不设数据库默认值**，由代码从 `Clock` 传入。
- 记录真实时间的字段（`recorded_at`、`created_at`、`updated_at`）可以默认 `now()`。

| 表 | 关键字段与约束 |
|---|---|
| `instance_identity` | 只有一行：`singleton boolean primary key default true check (singleton)`。字段：`environment`、`clock_mode`，都用 check 约束取值；另加一条 check：`(environment = 'sandbox') = (clock_mode = 'sim')`。还有 `created_at`、`created_by_version`。用触发器禁止 UPDATE 和 DELETE |
| `characters` | `id uuid pk`、`slug text unique`、`display_name`、`created_at` |
| `character_state` | 每个角色一行。`mode`：`normal`、`listen_only`、`paused`，**默认 `paused`**，新库不自动"活过来"。`last_heartbeat_at`（真实时间，可为空）、`life_progress_at`（世界时间）、`updated_at` |
| `domain_events` | `seq bigint generated always as identity primary key`、`event_id uuid unique`、`character_id`、`world_time`、`recorded_at`、`event_type text`、`actor text`、`subjects uuid[] default '{}'`、`payload jsonb default '{}'`、`trace_id`、`span_id`、`cause_event_id`、`schema_version int default 1`。索引：(character_id, world_time)、(trace_id)、(event_type, world_time)。**用触发器禁止 UPDATE 和 DELETE** |
| `decision_records` | `decision_id uuid pk`、`character_id`、`trace_id`（必填）、`world_time`、`recorded_at`、`trigger_kind`、`trigger_ref`、`conversation_id`（先不加外键）、`input_snapshot jsonb`、`decision jsonb`、`persona_version`、`prompt_version`、`params_version`、`model`、`llm_call_ids uuid[]`、`schema_version`。**禁止 UPDATE 和 DELETE** |
| `llm_calls` | `call_id uuid pk`、`character_id`、`trace_id`、`span_id`、`route`、`provider`、`model`、`reasoning_effort`、`status`（`in_flight`、`ok`、`error`、`timeout`、`invalid_output`）、`error_kind`、`input_tokens`、`output_tokens`、`cached_tokens`、`reasoning_tokens`、`cost numeric(12,6)`、`currency`、`latency_ms`、`started_at`、`finished_at`、`world_time`、`attempt int default 1`、`fallback_of`（引用本表）。**允许更新**：调用发出时先写 `in_flight`，返回后补全；预算闸门要用到在途调用 |
| `llm_call_payloads` | `call_id` 主键并引用 `llm_calls`；`request jsonb`、`response jsonb`；`retain_until timestamptz`，为空表示长期保留（被标注出戏的调用）。默认保留 30 天，由 M1 的代码设置 |
| `alarms` | `alarm_id uuid pk`、`character_id`、`kind`、`due_world_time`、`payload jsonb`、`status`（`pending`、`fired`、`cancelled`，默认 `pending`）、`dedupe_key`、`created_world_time`、`fired_world_time`、`cancelled_reason`。部分唯一索引：`(character_id, dedupe_key) where status = 'pending' and dedupe_key is not null`。部分索引：`(due_world_time) where status = 'pending'` |

**追加事件**（`store/events.py`）：`append_event(conn, *, character_id, event_type, world_time, actor, subjects=(), payload=None, trace_id=None, span_id=None, cause_event_id=None)`。

- 在调用方的事务里执行，返回 `seq` 和 `event_id`；
- `event_id` 用 `new_id()` 生成；
- 业务状态的变化和对应事件要能在同一个事务里提交。

### 4.6 环境隔离与启动校验

**`humanctl db create --config <配置>`**（`store/provision.py`）：

1. 用管理员身份连接 Postgres。用户 `postgres`，密码取 `POSTGRES_PASSWORD`，地址和端口同配置；可以用环境变量 `HUMAN_PG_ADMIN_DSN` 覆盖。
2. 创建登录账号 `database.user`：密码取 `HUMAN_DB_PASSWORD_<环境>`，`NOSUPERUSER NOCREATEDB NOCREATEROLE`。账号已存在就沿用，不改它。
3. **库已存在就拒绝**，非零退出，什么都不删。
4. 建库：`CREATE DATABASE <库> OWNER <账号>`，然后 `REVOKE CONNECT ON DATABASE <库> FROM PUBLIC`。这样其他环境的账号连不进来。
5. 用管理员身份在新库里执行 `CREATE EXTENSION IF NOT EXISTS vector`。
6. 换成这个环境的账号，执行迁移。然后在**同一个事务**里完成：
   - 写入 `instance_identity`；
   - 写入 `characters`：slug 取配置，显示名"姜海怡"；
   - 写入 `character_state`：模式为 `paused`，`life_progress_at` 取 `clock.now()`；
   - 追加一条 `system.db_created` 事件，世界时间取 `clock.now()`。沙盒用 `SimClock(clock.start)`，没写 start 就用当前真实时间。
7. 标识符一律用 `psycopg.sql.Identifier` 拼接。
8. 环境是 `production` 时，必须加 `--confirm-production` 才执行。

**`humanctl db migrate --config <配置>`**：先通过启动校验，再迁移。有新迁移被执行时，追加一条 `system.migrated` 事件。

**启动校验** `startup.check(config)`：`status`、`db migrate` 和以后的常驻进程都调用它。按以下顺序进行：

1. 配置合法（加载时已校验）。
2. 用这个环境自己的账号连接。
   - 连不上，报 `DatabaseUnavailable`，提示"先运行 make db-up"；
   - 被拒绝连接（没有这个库的 CONNECT 权限），报错要说明"这个账号不能连这个库，可能连错了环境"。
3. 连接账号是超级用户，就拒绝（`SuperuserNotAllowed`），因为超级用户绕过了环境隔离。
4. 没有 `instance_identity`，报 `DatabaseNotInitialized`。
5. 库里记的环境和配置不一致，报 `EnvironmentMismatch`；时钟不一致，报 `ClockMismatch`。两项**分别**判断，各有各的报错。
6. 配置开启了 QQ 时，`credential_dir/human-environment` 文件的内容（去掉空白）必须等于当前环境，否则报 `QQCredentialMismatch`。M8 才会真正创建这个目录，M0 只实现并测试这个校验。

**拒绝启动时不往库里写任何东西**，因为它可能连的是别的环境的库。

### 4.7 命令行 `humanctl`

- 全局参数 `--config`。
- `humanctl status`，输出用中文，例如：

```
环境：沙盒（sandbox）
时钟：模拟（sim）；生活进度：2026-11-26 周四 08:00
数据库：正常（human_sandbox @ 127.0.0.1:55432，迁移 1/1）
她的模式：暂停
最后心跳：无
```

  - 真实时钟的环境，显示当前北京时间；
  - 有待执行的迁移时，显示待执行的数量。
- **退出码**：

| 情况 | 退出码 |
|---|---|
| 正常 | 0 |
| 连不上数据库 | 1 |
| 拒绝启动（环境、时钟、QQ 凭证不符，或用超级用户连接） | 3 |
| 库还没初始化 | 4 |

- 所有输出都不出现密码。

## 5. 测试

**分层**：

- 目录 `tests/unit`、`tests/db`、`tests/scenario`、`tests/live`。在 `tests/conftest.py` 里按目录自动打上 `unit`、`db`、`scenario`、`live` 标记；开启 `--strict-markers`。
- 单元测试不连数据库，不读 `.env`。

**数据库测试**：

- 只能创建和使用 `human_test_` 开头的库和账号。每次测试会话用一个随机后缀，结束时先删库、再删账号。
- 夹具发现目标库或账号名不以 `human_test_` 开头，就直接失败。
- **绝不连接** `human_sandbox`、`human_rehearsal`、`human_qq_acceptance`、`human_production`。
- 测试账号的密码在夹具里随机生成，用 monkeypatch 设成环境变量，不读 `.env` 里的环境密码。管理员连接用 `POSTGRES_PASSWORD` 或 `HUMAN_PG_ADMIN_DSN`。
- Postgres 没起来时，数据库测试要**失败**并提示"先运行 make db-up"，不能悄悄跳过。

**要有的用例**：只写能区分对错的行为测试，不写只证明实现细节的机械测试。

单元测试：

- **SimClock**：多个等待者按到期顺序被唤醒；唤醒时 `now()` 等于各自的到期时间；被唤醒的任务又登记了更早的等待，在同一次推进里按顺序唤醒；往回拨报错；等一个已过去的时间立即返回。
- **RealClock**：分段睡眠期间，时间被人为改到截止时间之后（注入一个可控的时间源），最多一段之后醒来。
- **Rng**：同种子同名字序列相同；从一个子流多取数，不影响另一个子流。
- **ids**：UUIDv7 的版本位正确，连续生成单调递增；trace/span 编号的格式和"不全为 0"。
- **配置**：
  - 沙盒配 `real`、正式配 `sim` 都被拒绝；
  - 排练开启 QQ 被拒绝；
  - 未知字段被拒绝；
  - 密码不出现在 `repr`、`str` 和默认导出里。
- **启动校验的判断逻辑**（不连库）：环境不符、时钟不符、QQ 凭证标记不符，各报各的错。

数据库测试：

- **迁移**：在空库上执行，所有表都建好；再执行一遍，什么都不变；改动一个已执行的迁移文件（用临时目录里的副本），报 `MigrationError`。
- **只能追加**：`domain_events`、`decision_records`、`instance_identity` 的 UPDATE 和 DELETE 被拒绝。
- **建库**（走 provision 的真实入口，用测试名字）：
  - 建好后，库里有环境标记、角色、模式为"暂停"的状态行、一条 `system.db_created` 事件；
  - 事件的世界时间等于配置里的 `clock.start`；
  - 库已存在时，再建会被拒绝。
- **跨环境**（M0 验收的核心）：建两个测试环境，模拟"排练"和"正式"。
  - 拿排练的账号连正式的库，Postgres 直接拒绝；
  - 配置写"排练"、却用正式的账号连上正式的库：启动校验报 `EnvironmentMismatch`；
  - 库是 `sim`、配置是 `real`：报 `ClockMismatch`；
  - 拿超级用户连接：报 `SuperuserNotAllowed`。
- **真实入口**：
  - 通过 `humanctl` 跑一次 `status`：正常时退出码 0，输出里有"数据库：正常"；
  - 环境不符时退出码 3；
  - 两种情况的输出里都不出现密码。

## 6. 完成标准

全部在本机跑过并通过：

1. `make install && make lint`。
2. `make test-fast`。
3. `make db-up && make test`。
4. 建真实的开发库并检查：
   - `uv run humanctl db create --config config/sandbox.toml` 和 `--config config/rehearsal.toml` 都成功；
   - 两个库的 `uv run humanctl status` 都显示"数据库：正常"；
   - **不要**建 `qq_acceptance` 和 `production` 的库。
5. `make test-db-clean` 之后，没有残留的 `human_test_` 开头的库和账号。

## 7. 约束（硬性）

- **`.env` 里有模型平台的密钥。** 不得读取、打印、`cat`、`grep` 或解析它的内容，也不要跑 `env`、`printenv`、`docker compose config` 这类会输出变量值的命令。变量名看 `.env.example`。`.env` 里已经设好了 `POSTGRES_PASSWORD`、`HUMAN_DB_PASSWORD_SANDBOX`、`HUMAN_DB_PASSWORD_REHEARSAL`；代码通过配置加载读取它们。
- **不调用任何模型，不连接 QQ。** 除了安装依赖，不访问外网。
- **数据安全**：
  - 不删除任何非测试库、账号或数据卷；
  - 不跑 `docker compose down -v` 和 `docker volume rm`；
  - 不动和本项目无关的 Docker 容器。
- **git**：
  - 只在 `m0-foundation` 上提交，按路径暂存（不要 `git add -A` 或 `git add .`）；
  - 绝不暂存 `.env`、`.claude/settings.json`；
  - 不 push，不切分支，不 stash、reset、rebase，不修改已有提交。
- **系统**：不装系统级软件（brew 等）。Python 依赖只装进项目的 `.venv`。
- 如果你在内部把任务分给子代理，把这一节原样交给它们。整体结果由你负责。

## 8. 执行规则

1. 这是新功能，动手前不用先跑一遍基线测试。
2. 编码途中可以随时跑 ruff、mypy 这类秒级检查。不要每改一处就跑全部测试。
3. 按逻辑步骤提交，例如"骨架和工具链""core""数据库和迁移""环境隔离和命令行"。每次提交前，跑与这一步相关的测试并确认通过。提交信息沿用仓库风格：`类型: 中文简述`，比如 `feat: 时钟、随机数和编号`。
4. 全部写完后，按第 6 节跑完成标准。某一项失败就修，修完重跑同一条命令，最多 3 轮；仍然失败就停下来汇报。
5. 不要删除、跳过或放宽测试来让它通过。
6. 判断某个失败和本次改动无关时，不要 stash 或回滚。在汇报里写明失败的用例和判断理由。
7. 需要改动第 3 节允许范围以外的文件，或者发现本说明和实际情况冲突（比如某个库的接口和描述不符）时，停下来汇报原因，不要自行扩大范围。

## 9. 汇报（30 行以内）

1. 提交列表：哈希和提交信息。
2. 主要文件和各自做什么。
3. 偏离本说明的地方及理由。
4. 实际跑过的命令，以及各自通过和失败的数量。
5. ruff 禁止直接读系统时间的规则，验证结果如何。
6. 遗留问题、需要 Claude 决定的事。
