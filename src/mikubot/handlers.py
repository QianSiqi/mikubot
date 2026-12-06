import logging
import random
from typing import Any

from mikubot.ai import AIAssistant
from mikubot.client import (
    NapCatClient,
    extract_forward_ids,
    extract_image_urls,
    extract_plain_text,
)

logger = logging.getLogger(__name__)


def _get_session_id(event: dict[str, Any]) -> str:
    if event.get("message_type") == "group":
        return f"group:{event['group_id']}"
    return f"private:{event['user_id']}"


def _get_sender_label(event: dict[str, Any]) -> str | None:
    """Return 'nickname(user_id)' for group messages so history tracks who spoke."""
    if event.get("message_type") != "group":
        return None
    sender = event.get("sender") or {}
    name = str(sender.get("card") or sender.get("nickname") or "").strip()
    user_id = event.get("user_id")
    if name and user_id is not None:
        return f"{name}({user_id})"
    if name:
        return name
    return str(user_id) if user_id is not None else None


def _can_clear_context(event: dict[str, Any], admin_users: frozenset[int]) -> bool:
    """Allow private chat users to clear their own history; restrict group /clear to ADMIN_USERS."""
    if event.get("message_type") != "group":
        return True
    user_id = event.get("user_id")
    return user_id is not None and int(user_id) in admin_users


def register_handlers(bot: NapCatClient, ai: AIAssistant) -> None:
    """Register built-in commands and AI chat handlers."""

    @bot.on_command("ping")
    async def handle_ping(client: NapCatClient, event: dict[str, Any]) -> None:
        await client.reply(event, "pong!")

    @bot.on_command("clear")
    async def handle_clear(client: NapCatClient, event: dict[str, Any]) -> None:
        if not _can_clear_context(event, ai.config.admin_users):
            await client.reply(event, "只有机器人管理员才能清空群聊上下文哦~")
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
        if msg_type not in ("private", "group"):
            return

        session_id = _get_session_id(event)
        sender_label = _get_sender_label(event)

        if msg_type == "group" and not client.is_at_me(event):
            plain_text = extract_plain_text(event)
            plain_imgs = extract_image_urls(event)
            has_forward = bool(extract_forward_ids(event))
            if not plain_text and not plain_imgs and not has_forward:
                return

            if random.random() >= ai.config.group_random_reply_prob:
                notes: list[str] = []
                if plain_text:
                    notes.append(plain_text)
                if plain_imgs:
                    notes.append(f"[附带 {len(plain_imgs)} 张图片]")
                if has_forward:
                    notes.append("[聊天记录]")
                await ai.record_group_message(
                    session_id,
                    " ".join(notes),
                    sender_label=sender_label,
                )
                return

        text, image_urls = await client.extract_message_content(event)

        quoted = await client.get_quoted_message(event)
        if quoted is not None:
            quoted_summary, quoted_images = quoted
            text = f"{quoted_summary}\n{text}".strip()
            image_urls = [*quoted_images, *image_urls]

        if not text and not image_urls:
            return
        try:
            reply_text = await ai.chat(
                session_id,
                text,
                image_urls=image_urls,
                sender_label=sender_label,
            )
        except Exception as exc:
            logger.exception("AI chat failed for session %s", session_id)
            reply_text = f"请求 AI 失败：{exc}"

        if msg_type == "group":
            reply_style = random.choice(["quote", "plain", "at"])
        else:
            reply_style = random.choice(["quote", "plain"])
        await client.reply(event, reply_text, style=reply_style)
