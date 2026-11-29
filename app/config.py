"""Единственное место чтения и проверки настроек приложения."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aiogram.utils.token import TokenValidationError, validate_token
from dotenv import dotenv_values


class ConfigError(ValueError):
    """Ошибка настройки без секретных значений в сообщении."""


@dataclass(frozen=True)
class Settings:
    bot_token: str = field(repr=False)
    postgres_password: str = field(repr=False)
    telegram_proxy_url: str = field(default="", repr=False)
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432
    postgres_db: str = "bot"
    postgres_user: str = "bot"
    log_level: str = "INFO"
    health_port: int = 8080
    llm_base_url: str = field(default="", repr=False)
    llm_api_key: str = field(default="", repr=False)
    llm_model: str = ""
    llm_timeout: int = 90
    history_max_messages: int = 12
    history_max_chars: int = 12000
    lab2_model: str = ""
    lab2_routing_mode: str = "structured"
    lab2_schedule_file: str = ""
    lab2_schedule_timezone: str = "Europe/Moscow"

    def require_llm(self) -> None:
        for name, value in {
            "LLM_BASE_URL": self.llm_base_url,
            "LLM_API_KEY": self.llm_api_key,
            "LLM_MODEL": self.llm_model,
        }.items():
            if not value:
                raise ConfigError(f"{name}: задайте параметр языковой модели в .env.")

    @classmethod
    def load(
        cls, env_file: Path | str = ".env", *, environ: Mapping[str, str] | None = None
    ) -> "Settings":
        values = {
            **dotenv_values(env_file, interpolate=False),
            **(os.environ if environ is None else environ),
        }

        def value(key: str, default: str = "") -> str:
            return values.get(key) or default

        def integer(key: str, default: str, maximum: int, description: str) -> int:
            try:
                result = int(value(key, default))
                if not 1 <= result <= maximum:
                    raise ValueError
                return result
            except ValueError:
                raise ConfigError(f"{key}: {description} от 1 до {maximum}.") from None

        token = value("BOT_TOKEN")
        try:
            validate_token(token)
        except TokenValidationError:
            raise ConfigError("BOT_TOKEN: укажите токен, полученный у BotFather.") from None
        password = value("POSTGRES_PASSWORD")
        if not password:
            raise ConfigError("POSTGRES_PASSWORD: пароль базы данных не задан.")
        proxy = value("TELEGRAM_PROXY_URL")
        if proxy:
            try:
                parsed = urlsplit(proxy)
                if (
                    parsed.scheme not in {"http", "socks5"}
                    or not parsed.hostname
                    or not parsed.port
                    or parsed.path not in {"", "/"}
                    or parsed.query
                    or parsed.fragment
                ):
                    raise ValueError
            except ValueError:
                raise ConfigError(
                    "TELEGRAM_PROXY_URL: нужен http://host:port или socks5://host:port; "
                    "при необходимости добавьте user:password@."
                ) from None
        level = value("LOG_LEVEL", "INFO").upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ConfigError("LOG_LEVEL: используйте DEBUG, INFO, WARNING, ERROR или CRITICAL.")
        llm_base_url = value("LLM_BASE_URL").strip().rstrip("/")
        if llm_base_url:
            try:
                parsed = urlsplit(llm_base_url)
                if (
                    parsed.scheme not in {"http", "https"}
                    or not parsed.hostname
                    or parsed.username is not None
                    or parsed.port == 0
                    or parsed.query
                    or parsed.fragment
                    or parsed.path.endswith("/chat/completions")
                    or any(char.isspace() for char in llm_base_url)
                ):
                    raise ValueError
            except ValueError:
                raise ConfigError(
                    "LLM_BASE_URL: укажите базовый URL HTTP(S) API без ключа и /chat/completions."
                ) from None
        routing_mode = value("LAB2_ROUTING_MODE", "structured").strip()
        if routing_mode not in {"structured", "native"}:
            raise ConfigError("LAB2_ROUTING_MODE: используйте structured или native.")
        schedule_zone = value("LAB2_SCHEDULE_TIMEZONE", "Europe/Moscow").strip()
        try:
            ZoneInfo(schedule_zone)
        except (ValueError, ZoneInfoNotFoundError):
            raise ConfigError("LAB2_SCHEDULE_TIMEZONE: укажите существующую зону IANA.") from None
        return cls(
            bot_token=token,
            postgres_password=password,
            telegram_proxy_url=proxy,
            postgres_host=value("POSTGRES_HOST", "127.0.0.1"),
            postgres_port=integer("POSTGRES_PORT", "5432", 65535, "нужен номер порта"),
            postgres_db=value("POSTGRES_DB", "bot"),
            postgres_user=value("POSTGRES_USER", "bot"),
            log_level=level,
            health_port=integer("HEALTH_PORT", "8080", 65535, "нужен номер порта"),
            llm_base_url=llm_base_url,
            llm_api_key=value("LLM_API_KEY").strip(),
            llm_model=value("LLM_MODEL").strip(),
            llm_timeout=integer("LLM_TIMEOUT", "90", 600, "нужен таймаут в секундах"),
            history_max_messages=integer(
                "HISTORY_MAX_MESSAGES", "12", 200, "нужно количество сообщений"
            ),
            history_max_chars=integer("HISTORY_MAX_CHARS", "12000", 200000, "нужен лимит символов"),
            lab2_model=value("LAB2_MODEL").strip(),
            lab2_routing_mode=routing_mode,
            lab2_schedule_file=value("LAB2_SCHEDULE_FILE").strip(),
            lab2_schedule_timezone=schedule_zone,
        )
