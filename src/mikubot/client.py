import asyncio
from collections.abc import Awaitable, Callable
import html
import json
import logging
import re
from typing import Any
import uuid

import websockets
from websockets.asyncio.client import ClientConnection

logger = logging.getLogger(__name__)

MessageHandler = Callable[["NapCatClient", dict[str, Any]], Awaitable[None]]
_CQ_TAG_RE = re.compile(r"\[CQ:[^\]]+\]")
_CQ_IMAGE_URL_RE = re.compile(r"\[CQ:image,[^\]]*url=([^,\]]+)")
_CQ_REPLY_RE = re.compile(r"\[CQ:reply,[^\]]*id=([^,\]]+)")


def extract_reply_id(event: dict[str, Any]) -> str | None:
    """Extract the quoted message_id from an OneBot 11 reply segment if present."""
    message = event.get("message")
    if isinstance(message, list):
        for seg in message:
            if isinstance(seg, dict) and seg.get("type") == "reply":
                msg_id = (seg.get("data") or {}).get("id")
                if msg_id is not None and str(msg_id).strip():
                    return str(msg_id).strip()
        return None

    raw = message if isinstance(message, str) else str(event.get("raw_message", ""))
    match = _CQ_REPLY_RE.search(raw)
    return match.group(1).strip() if match else None


def extract_plain_text(event: dict[str, Any]) -> str:
    """Extract plain text from an OneBot 11 message event."""
    message = event.get("message")
    if isinstance(message, list):
        parts = [
            seg.get("data", {}).get("text", "")
            for seg in message
            if isinstance(seg, dict) and seg.get("type") == "text"
        ]
        return "".join(parts).strip()
    if isinstance(message, str):
        return _CQ_TAG_RE.sub("", message).strip()
    return _CQ_TAG_RE.sub("", str(event.get("raw_message", ""))).strip()


def extract_image_urls(event: dict[str, Any]) -> list[str]:
    """Extract image URLs from an OneBot 11 message event."""
    urls: list[str] = []
    message = event.get("message")
    if isinstance(message, list):
        for seg in message:
            if not isinstance(seg, dict) or seg.get("type") != "image":
                continue
            data = seg.get("data") or {}
            candidate = data.get("url") or data.get("file") or ""
            if isinstance(candidate, str) and candidate.startswith(("http://", "https://")):
                urls.append(html.unescape(candidate))
        return urls

    raw = message if isinstance(message, str) else str(event.get("raw_message", ""))
    for match in _CQ_IMAGE_URL_RE.finditer(raw):
        url = html.unescape(match.group(1))
        if url.startswith(("http://", "https://")):
            urls.append(url)
    return urls


class NapCatClient:
    """Lightweight async OneBot 11 WebSocket client for NapCat."""

    def __init__(
        self,
        ws_url: str,
        token: str | None = None,
        command_prefix: str = "/",
        reconnect_interval: float = 5.0,
    ) -> None:
        self.ws_url = ws_url
        self.token = token
        self.command_prefix = command_prefix
        self.reconnect_interval = reconnect_interval

        self._ws: ClientConnection | None = None
        self.self_id: int | None = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._message_handlers: list[MessageHandler] = []
        self._command_handlers: dict[str, MessageHandler] = {}

    def is_at_me(self, event: dict[str, Any]) -> bool:
        """Check whether a group message event mentions the bot."""
        bot_id = event.get("self_id") or self.self_id
        if bot_id is None:
            return False
        bot_id_str = str(bot_id)

        message = event.get("message")
        if isinstance(message, list):
            for seg in message:
                if (
                    isinstance(seg, dict)
                    and seg.get("type") == "at"
                    and str(seg.get("data", {}).get("qq", "")) == bot_id_str
                ):
                    return True

        raw = str(event.get("raw_message", ""))
        return f"[CQ:at,qq={bot_id_str}]" in raw or f"[CQ:at,qq={bot_id_str}," in raw

    def on_message(self, func: MessageHandler) -> MessageHandler:
        """Register a handler for all incoming message events."""
        self._message_handlers.append(func)
        return func

    def on_command(self, name: str) -> Callable[[MessageHandler], MessageHandler]:
        """Register a handler for a prefixed text command."""

        def decorator(func: MessageHandler) -> MessageHandler:
            self._command_handlers[name] = func
            return func

        return decorator

    async def call_api(
        self,
        action: str,
        params: dict[str, Any] | None = None,
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        """Send an OneBot 11 API request over WebSocket and await its response."""
        if self._ws is None:
            raise RuntimeError("WebSocket is not connected")

        echo = uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[echo] = future

        payload = {
            "action": action,
            "params": params or {},
            "echo": echo,
        }
        try:
            await self._ws.send(json.dumps(payload, ensure_ascii=False))
            return await asyncio.wait_for(future, timeout=timeout)
        finally:
            self._pending.pop(echo, None)

    async def send_private_msg(
        self,
        user_id: int,
        message: str | list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Send a private message to a QQ user."""
        return await self.call_api(
            "send_private_msg",
            {"user_id": user_id, "message": message},
        )

    async def send_group_msg(
        self,
        group_id: int,
        message: str | list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Send a message to a QQ group."""
        return await self.call_api(
            "send_group_msg",
            {"group_id": group_id, "message": message},
        )

    async def get_quoted_message(
        self,
        event: dict[str, Any],
    ) -> tuple[str, list[str]] | None:
        """Fetch quoted message summary and image URLs via OneBot get_msg."""
        reply_id = extract_reply_id(event)
        if not reply_id:
            return None
        try:
            msg_id: int | str = int(reply_id) if reply_id.lstrip("-").isdigit() else reply_id
            resp = await self.call_api("get_msg", {"message_id": msg_id}, timeout=5.0)
            data = resp.get("data")
            if not isinstance(data, dict):
                return None
            sender = data.get("sender") or {}
            sender_name = str(
                sender.get("card") or sender.get("nickname") or data.get("user_id") or "某人"
            ).strip()
            quoted_text = extract_plain_text(data)
            quoted_images = extract_image_urls(data)
            if not quoted_text and not quoted_images:
                return None
            summary = f"[引用 {sender_name}: {quoted_text or '[图片]'}]"
            return summary, quoted_images
        except Exception:
            logger.warning("Failed to fetch quoted message id=%s", reply_id, exc_info=True)
            return None

    async def reply(
        self,
        event: dict[str, Any],
        message: str,
        *,
        quote: bool = False,
    ) -> dict[str, Any]:
        """Reply to either a group or private message event, optionally quoting it."""
        payload: str | list[dict[str, Any]] = message
        msg_id = event.get("message_id")
        if quote and msg_id is not None:
            payload = [
                {"type": "reply", "data": {"id": str(msg_id)}},
                {"type": "text", "data": {"text": message}},
            ]

        if event.get("message_type") == "group":
            return await self.send_group_msg(int(event["group_id"]), payload)
        return await self.send_private_msg(int(event["user_id"]), payload)

    async def _handle_payload(self, raw: str) -> None:
        data: dict[str, Any] = json.loads(raw)

        # API response matched by echo
        echo = data.get("echo")
        if isinstance(echo, str) and echo in self._pending:
            future = self._pending[echo]
            if not future.done():
                future.set_result(data)
            return

        if "self_id" in data and data["self_id"] is not None:
            self.self_id = int(data["self_id"])

        post_type = data.get("post_type")
        if post_type == "meta_event":
            if data.get("meta_event_type") == "lifecycle":
                logger.info("NapCat connected (self_id=%s)", data.get("self_id"))
            return

        if post_type == "message":
            await self._dispatch_message(data)

    async def _dispatch_message(self, event: dict[str, Any]) -> None:
        text = extract_plain_text(event)
        if text.startswith(self.command_prefix):
            cmd_body = text[len(self.command_prefix) :].strip()
            if cmd_body:
                cmd_name = cmd_body.split(maxsplit=1)[0]
                handler = self._command_handlers.get(cmd_name)
                if handler is not None:
                    await handler(self, event)
                    return

        for handler in self._message_handlers:
            await handler(self, event)

    async def run(self) -> None:
        """Connect to NapCat and process events with automatic reconnection."""
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else None

        while True:
            try:
                logger.info("Connecting to NapCat at %s ...", self.ws_url)
                async with websockets.connect(
                    self.ws_url,
                    additional_headers=headers,
                ) as ws:
                    self._ws = ws
                    logger.info("WebSocket connected.")
                    async for raw in ws:
                        if isinstance(raw, bytes):
                            raw = raw.decode("utf-8")
                        asyncio.create_task(self._safe_handle(raw))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Disconnected (%s). Reconnecting in %.1fs...",
                    exc,
                    self.reconnect_interval,
                )
            finally:
                self._ws = None
                for future in self._pending.values():
                    if not future.done():
                        future.set_exception(ConnectionError("WebSocket disconnected"))
                self._pending.clear()

            await asyncio.sleep(self.reconnect_interval)

    async def _safe_handle(self, raw: str) -> None:
        try:
            await self._handle_payload(raw)
        except Exception:
            logger.exception("Error handling incoming payload")
