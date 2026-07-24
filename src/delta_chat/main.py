"""ASGI entrypoint: ``uvicorn delta_chat.main:app``."""

from delta_chat.api.app import app, create_app

__all__ = ["app", "create_app"]
