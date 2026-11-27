运行 `make test-live` 需要 OpenDesign 凭证并会产生模型费用。命令为配置中每个模型和思考级别组合发送一个短请求，并为 DeepSeek 额外验证一次输出截断。

通过验证的回复写入 `tests/cassettes/live_smoke.json`，供单元测试离线回放。

`uv run --no-env-file pytest -s tests/live/test_private_chat_smoke.py` 单独验收 M2a。它用隔离测试库，分别让 `deepseek-v4.1-flash` 和 `glm-5.3-flash` 跑同一段三轮私聊，再核对模拟渠道的送达记录和每轮实际成功的模型。命令需要 OpenDesign 凭证并会产生模型费用。
