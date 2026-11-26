# 姜海怡

## 本地运行

准备 uv 管理的 CPython 3.12、Docker 和本机的 `pgvector/pgvector:0.8.2-pg16` 镜像。按 `.env.example` 为本地 `.env` 设置 PostgreSQL 管理员、沙盒和排练账号的密码。

```sh
make install
make db-up
uv run humanctl db create --config config/sandbox.toml
uv run humanctl status
```

用 `make db-down` 停库并保留数据卷。用 `--config` 或 `HUMAN_CONFIG` 选择环境，默认使用沙盒。

## 测试

`make test-fast` 运行单元测试。启动数据库后，`make test` 运行单元、数据库和场景测试。数据库测试使用独立的 `human_test_` 库和账号。`make test-db-clean` 清理测试中断后的残留。

`make lint` 运行静态检查，`make fmt` 格式化代码。`make test-live` 运行真模型测试，M0 暂无此类用例。

## 目录

- `config/` 存放四个环境的配置。
- `src/human/` 存放命令行、时钟、启动校验和数据库代码。
- `tests/` 按单元、数据库、场景和真模型分层。
