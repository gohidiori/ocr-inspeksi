from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_host: str = "0.0.0.0"
    app_port: int = 8000
    app_workers: int = 1
    app_log_level: str = "info"

    demo_mode: bool = False

    vllm_base_url: str = "http://vllm:8001/v1"
    vlm_model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    vlm_api_key: str = "local-dummy-key"
    vlm_max_tokens: int = 1024
    vlm_temperature: float = 0.1
    vlm_timeout: int = 60

    paddle_use_gpu: bool = True
    paddle_lang: str = "en"
    fallback_enabled: bool = True

    redis_url: str = "redis://redis:6379/0"
    queue_enabled: bool = True
    batch_size: int = 20
    batch_timeout_seconds: int = 10

    confidence_threshold: float = 0.75
    exif_priority: bool = True

    master_db_url: str | None = None
    archive_dir: str = "/data/archive"
    raw_image_retention_days: int = 1825


@lru_cache
def get_settings() -> Settings:
    return Settings()