运行 `make test-live` 需要 OpenDesign 凭证并会产生模型费用。命令为配置中每个模型和思考级别组合发送一个短请求，并为 DeepSeek 额外验证一次输出截断。

通过验证的回复写入 `tests/cassettes/live_smoke.json`，供单元测试离线回放。
