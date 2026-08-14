from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)


class BatchAggregator:
    """Aggregasi sederhana untuk mode batch (non-Redis, in-process).

    Untuk skala production dengan Redis+RQ, gunakan worker terpisah (lihat README).
    """

    def __init__(self) -> None:
        s = get_settings()
        self.batch_size = s.batch_size
        self.timeout = s.batch_timeout_seconds

    async def process_batch(self, images: list[Any], processor: Any) -> list[Any]:
        tasks = [processor(img) for img in images]
        return await asyncio.gather(*tasks, return_exceptions=True)