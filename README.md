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

排练库的 `humanctl blind` 需要四个候选模型、`var/` 下的输出目录，以及允许付费的 `--allow-spend`。它生成盲评稿、版本答案和用量统计。

## 目录

- `config/` 存放四个环境的配置。
- `src/human/` 存放命令行、时钟、启动校验和数据库代码。
- `tests/` 按单元、数据库、场景和真模型分层。
