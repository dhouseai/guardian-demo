# component: llm_client
# role: local_llm_vram_reservation
# consumes: guardian/shared/hardware_scheduler.py, guardian/shared/model_reservations.py,
#           guardian/shared/vram_budget.py, guardian/shared/vram_scheduler.py
# produces: local_reservation
# db_role: none

"""The VRAM reservation a direct local llm_client call takes (split out of
llm_client.py, which re-exports local_reservation). A call through the model
host takes none here: the host holds its models' resident reservations."""

import math
from typing import Optional, Tuple

from guardian.shared.hardware_scheduler import MB_PER_GB, TIER_EXCLUSIVE
from guardian.shared.model_reservations import reservation_for
from guardian.shared.vram_budget import DOES_NOT_FIT, published_fit, published_usable_mb
from guardian.shared.vram_scheduler import require_within_safety_buffer


def local_reservation(
    model: str, required_vram_gb: Optional[float] = None, redis_client=None
) -> Tuple[int, str]:
    """(MB, tier) a local call must reserve. Without an override: this
    machine's fit-check result for model, as the model host published it
    (HERA-024-SUB-5-BUG-1 D14; needs redis_client), at the host's effective
    tier, else model's measured reservation at its table tier (Tier 1 for the
    teacher rows, Tier 2 otherwise). With one, for a model the host has
    published nothing for: that amount at Tier 1, since its parameter count
    isn't known here (Phase 3 Q2). ValueError for an invalid override, an
    override for a model the host has a result for (its reservation and tier
    are the host's, Q2), a model this machine's fit check refused (with its
    suggestion), or an unmeasured model without one; VramSafetyBufferExceeded
    for an override beyond the usable budget (the published one, if any: D15)."""
    fit = published_fit(redis_client, model) if redis_client is not None else None
    if fit is not None and fit.verdict == DOES_NOT_FIT:
        hint = f"; try {fit.suggestion}" if fit.suggestion else ""
        raise ValueError(f"this machine's fit check refused local model {model!r}{hint}")
    if required_vram_gb is None:
        if fit is not None:
            return fit.reservation_mb, fit.tier
        try:
            row = reservation_for(model)
        except KeyError:
            raise ValueError(
                f"no measured VRAM reservation for local model {model!r}: add it to "
                "model_reservations or pass required_vram_gb"
            ) from None
        return row.reservation_mb, row.tier
    if (
        isinstance(required_vram_gb, bool)
        or not isinstance(required_vram_gb, (int, float))
        or not math.isfinite(required_vram_gb)
        or required_vram_gb <= 0
    ):
        raise ValueError("required_vram_gb must be a positive finite number")
    if fit is not None:
        raise ValueError(
            f"the model host decides local model {model!r}'s reservation and tier; "
            "don't pass required_vram_gb for it"
        )
    budget = published_usable_mb(redis_client) if redis_client is not None else None
    require_within_safety_buffer(
        model, required_vram_gb, None if budget is None else budget / MB_PER_GB
    )
    # Round first so float error can't add a megabyte (1.1 GB -> 1,100 MB).
    return math.ceil(round(required_vram_gb * MB_PER_GB, 6)), TIER_EXCLUSIVE
