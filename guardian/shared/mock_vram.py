# component: shared_mimo_hub
# role: hardware_guardrail_mock
# consumes: none
# produces: MockVramSemaphore
# db_role: none

import logging
from contextlib import contextmanager
from typing import Iterator

logger = logging.getLogger(__name__)


@contextmanager
def MockVramSemaphore(
    component_name: str,
    required_vram_gb: float = 2.0,
) -> Iterator[None]:
    """Mock atomic VRAM mutex for the RTX 5070 Ti hardware guardrail.

    Guarantees that high-parameter models and audit tasks never run
    simultaneously on the GPU, preserving host stability.
    """
    logger.debug(
        "[VRAM LOCK] Component %s acquired mutex with %sGB buffer.",
        component_name,
        required_vram_gb,
    )
    try:
        yield
    finally:
        logger.debug(
            "[VRAM LOCK] Component %s released mutex cleanly.",
            component_name,
        )
