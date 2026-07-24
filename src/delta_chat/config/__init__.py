"""Config package — settings + DI container."""

from delta_chat.config.container import Container, build_container
from delta_chat.config.settings import Settings, get_settings

__all__ = [
    "Container",
    "Settings",
    "build_container",
    "get_settings",
]
