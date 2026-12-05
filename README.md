# mikubot

基于 Python 与 NapCat（OneBot 11 协议）的异步 QQ 机器人，接入 OpenAI 兼容中转站（`gpt-6-luna`）与 DeepSeek 网络搜索工具（`web_search`）。

## 环境准备

已使用 `uv` 初始化虚拟环境（`.venv`）。如需同步依赖：

```bash
uv sync
```

## 配置 NapCat

1. 启动 NapCat 并登录 QQ。
2. 在 NapCat WebUI 的「网络配置」中新建并启用一个 **WebSocket 服务器（正向 WS）**：
   - Host: `127.0.0.1`
   - Port: `3001`
   - Message Format: `Array` 或 `String` 均可
   - Token: 可选，若填写需与 `.env` 中保持一致

## 配置与运行

1. 复制 `.env.example` 为 `.env`，并填写以下配置：
   - `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`OPENAI_MODEL`（默认 `gpt-6-luna`）
   - `DEEPSEEK_API_KEY`（用于模型触发 `web_search` 时调用 DeepSeek 搜索接口 `https://api.deepseek.com/v1/tools/search`）
2. 启动机器人：

```bash
uv run mikubot
```

## 使用方式

- **私聊**：直接发送消息即可与 AI 对话
- **群聊**：`@机器人 <内容>` 触发 AI 对话（需要联网时模型会自动调用 `web_search`）
- **内置指令**：
  - `/ping` — 测试机器人是否在线
  - `/clear` — 清空当前私聊/群聊的对话上下文
  - `/help` — 显示帮助信息
