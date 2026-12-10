import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

MAX_OBSERVATION_LENGTH = int(os.getenv("MAX_OBSERVATION_LENGTH", "4000"))


def good_defaults(items: Optional[list] = None):
    if items is None:
        items = []
    items.append(1)
    return items


def check_length(observation: str) -> str:
    if len(observation) > MAX_OBSERVATION_LENGTH:
        return observation[:MAX_OBSERVATION_LENGTH]
    return observation


def log_status(status: str) -> None:
    logger.info("status=%s", status)
