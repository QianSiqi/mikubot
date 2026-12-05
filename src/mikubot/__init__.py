import asyncio
import logging

from mikubot.ai import AIAssistant
from mikubot.client import NapCatClient
from mikubot.config import load_config
from mikubot.handlers import register_handlers


def main() -> None:
    """Entry point for mikubot."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = load_config()
    bot = NapCatClient(
        ws_url=config.ws_url,
        token=config.token,
        command_prefix=config.command_prefix,
        reconnect_interval=config.reconnect_interval,
    )
    ai = AIAssistant(config)
    register_handlers(bot, ai)

    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        logging.info("Bot stopped.")
