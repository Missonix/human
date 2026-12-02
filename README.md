# 姜海怡

## 本地运行

准备 uv 管理的 CPython 3.12、Docker 和本机的 `pgvector/pgvector:0.8.2-pg16` 镜像。按 `.env.example` 为本地 `.env` 设置 PostgreSQL 管理员、沙盒和排练账号的密码。调用真模型还需要设置 `OPENDESIGN_API_KEY`。

```sh
make install
make db-up
uv run humanctl db create --config config/sandbox.toml
uv run humanctl status
```

用 `make db-down` 停库并保留数据卷。用 `--config` 或 `HUMAN_CONFIG` 选择环境，默认使用沙盒。

## 测试

`make test-fast` 运行单元测试。启动数据库后，`make test` 运行单元、数据库和场景测试。数据库测试使用独立的 `human_test_` 库和账号。`make test-db-clean` 清理测试中断后的残留。

`make lint` 运行静态检查，`make fmt` 格式化代码。`make test-live` 会调用 OpenDesign 并产生费用，录制结果保存在 `tests/cassettes/live_smoke.json`，单元测试离线回放这份记录。

## 模型调用

`config/llm.toml` 配置路由、备用模型、价格、预算和熔断。环境配置的 `llm_config` 可指定同目录下的其他配置文件。业务通过 `human.llm.service.LLM` 提交路由、消息和带有 JSON 样例的 Pydantic 输出模型。

```sh
uv run humanctl db migrate --config config/rehearsal.toml
uv run humanctl --config config/rehearsal.toml llm ping --route chat --model deepseek-v4.1-flash
uv run humanctl --config config/rehearsal.toml llm purge
```

`ping` 发出一次请求。`bench` 使用 `--prefix-file` 和 `--prefix-chars` 指定共同前缀，最多发出 100 次请求，并发最多 3，需显式提供 `--allow-spend`。两条命令都需要真实时钟。`purge` 删除已到保留期限的请求和回复。用量账本保留。

## 私聊

沙盒默认使用假模型，模拟时间以 60 倍速运行。新库默认暂停，进入终端后用 `/mode normal` 开始聊天。每行是一条消息，也可以从管道输入。

```sh
uv run humanctl chat --config config/sandbox.toml --as 小周
```

`/time +30m`、`/time +3h`、`/time +2d` 和 `/time 2026-11-30 20:00` 可在沙盒快进。用 `/quit` 或 EOF 退出。排练库的 `humanctl run --config config/rehearsal.toml` 使用真实时钟和真模型。独立的 `humanctl mode normal|paused` 可切换对应环境的模式。

排练库的 `humanctl blind` 通过 `--models` 接收 2–26 个不同的候选模型，通过 `--out` 指定 `var/` 下的输出目录，并要求显式提供 `--allow-spend`。可用 `--scripts` 指定要跑的脚本 ID，省略时运行全部脚本。模型名和脚本 ID 均以逗号分隔。命令生成盲评稿、版本答案和用量统计。

```sh
uv run humanctl blind --config config/rehearsal.toml \
  --models deepseek-v4-pro,kimi-k2.7-code,mimo-v2.6-flash,hy4-flash,deepseek-v4.1-flash,hy4 \
  --scripts 05-online-order,08-group-slides \
  --out var/blind/example --allow-spend
```

`humanctl blind-interactive` 在排练环境运行动态双向盲评。候选模型扮演姜海怡，固定对手模型跟随各版本实际发出的消息开场或回应。时间线记录主动发起、等待未回和晚点复议。`--peer-model` 默认 `deepseek-v4-pro`，省略 `--scripts` 会运行全部动态脚本。`--out` 必须是 `var/blind/` 下的直接子目录。

```sh
uv run humanctl blind-interactive --config config/rehearsal.toml \
  --models deepseek-v4-pro,kimi-k2.7-code,mimo-v2.6-flash,hy4-flash,deepseek-v4.1-flash,hy4 \
  --scripts i01-crush-distant,i04-lover-quarrel \
  --out var/blind/interactive-example --allow-spend
```

把 `review.html` 或 `review.md` 交给评委。HTML 支持整段读、按节拍并排和评分导出。`answers.json` 用于解盲，`statistics.json` 分别记录候选和对手的用量，并标记因对手故障中止的版本。

## 群聊盲评

`humanctl blind-group` 在排练环境运行熟人约饭群和毕业班活动群两份跨日脚本。候选模型扮演姜海怡，固定群演模型按节拍扮演指定群友。省略 `--scripts` 会运行两份脚本，`--out` 使用 `var/blind/` 下的新批次目录。

```sh
uv run humanctl blind-group --config config/rehearsal.toml \
  --models deepseek-v4-pro,mimo-v2.6-flash,kimi-k2.7-code \
  --member-model deepseek-v4-pro --seed 42 --concurrency 2 \
  --out var/blind/group-example --allow-spend
```

公开的 `review.html` 和 `review.md` 显示群成员、引用和正式提醒，只有姜海怡参与评分。私有的 `statistics.json` 分别记录发言率和已读不回率。旁聊和公开话题按相应剧本节拍有群友发言统计，点名以实际结构化提醒为准。比例按实际出现且取得有效决策的机会计算，技术失败与待复议结果分列。候选和群演各记正式定向、格式归一化及费用。`answers.json` 用于解盲。

## 目录

- `config/` 存放四个环境的配置。
- `src/human/` 存放命令行、时钟、启动校验和数据库代码。
- `tests/` 按单元、数据库、场景和真模型分层。
