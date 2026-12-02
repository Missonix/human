# 项目 Agent 指令入口

- **Antigravity（主 Agent）**：遵循根目录 [GEMINI.md](GEMINI.md) 中的主 Agent 职责与工作流，加载 `.agents/rules/` 中的项目记忆与交接上下文，并严格遵守 [.codex/AGENTS.md](.codex/AGENTS.md) 中的“开发约定（oil-dev）”。
- **Codex（执行与评审 Agent）**：开始工作前，读取并遵循 [.codex/AGENTS.md](.codex/AGENTS.md) 中的角色分工和项目规则。
