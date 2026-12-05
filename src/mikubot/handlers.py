import logging
from typing import Any

from mikubot.ai import AIAssistant
from mikubot.client import NapCatClient, extract_image_urls, extract_plain_text

logger = logging.getLogger(__name__)


def _get_session_id(event: dict[str, Any]) -> str:
    if event.get("message_type") == "group":
        return f"group:{event['group_id']}"
    return f"private:{event['user_id']}"


def _can_clear_context(event: dict[str, Any], admin_users: frozenset[int]) -> bool:
    """Allow private chat users to clear their own history; restrict group /clear to admins."""
    if event.get("message_type") != "group":
        return True
    user_id = event.get("user_id")
    if user_id is not None and int(user_id) in admin_users:
        return True
    role = (event.get("sender") or {}).get("role")
    return role in ("owner", "admin")


def register_handlers(bot: NapCatClient, ai: AIAssistant) -> None:
    """Register built-in commands and AI chat handlers."""

    @bot.on_command("ping")
    async def handle_ping(client: NapCatClient, event: dict[str, Any]) -> None:
        await client.reply(event, "pong!")

    @bot.on_command("clear")
    async def handle_clear(client: NapCatClient, event: dict[str, Any]) -> None:
        if not _can_clear_context(event, ai.config.admin_users):
            await client.reply(event, "只有群主、群管理员或机器人管理员才能清空群聊上下文哦~")
            return
        ai.clear_history(_get_session_id(event))
        await client.reply(event, "已清空当前对话上下文。")

    @bot.on_command("help")
    async def handle_help(client: NapCatClient, event: dict[str, Any]) -> None:
        prefix = client.command_prefix
        await client.reply(
            event,
            "可用指令:\n"
            f"{prefix}ping - 测试连通性\n"
            f"{prefix}clear - 清空当前对话上下文\n"
            f"{prefix}help - 查看帮助\n\n"
            "对话方式：私聊直接发送消息，或在群里 @我 即可对话（支持联网搜索）。",
        )

    @bot.on_message
    async def handle_ai_chat(client: NapCatClient, event: dict[str, Any]) -> None:
        msg_type = event.get("message_type")
        if msg_type == "group" and not client.is_at_me(event):
            return
        if msg_type not in ("private", "group"):
            return

        text = extract_plain_text(event)
        image_urls = extract_image_urls(event)
        if not text and not image_urls:
            return

        session_id = _get_session_id(event)
        try:
            reply_text = await ai.chat(session_id, text, image_urls=image_urls)
        except Exception as exc:
            logger.exception("AI chat failed for session %s", session_id)
            reply_text = f"请求 AI 失败：{exc}"

        await client.reply(event, reply_text)
