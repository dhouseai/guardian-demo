# component: shared_mimo_hub
# role: published_machine_vram_budget
# consumes: redis
# produces: publish_usable_mb, published_usable_mb, clear_usable_mb, PublishedFit,
#           publish_fits, published_fit
# db_role: redis_read_write

"""What the model host tells every other service about its GPU machine, in
Redis (HERA-024-SUB-5-BUG-1-SUB-3; decisions D14 and D15, close-out A2 and A7).

The model host is the only HERA process on the GPU machine (SUB-6 R1), so it
is the only one that can read the GPU. It publishes two things:

- the usable budget (vram_budget:usable_mb): the SP-1 rule (model_fit/budget.py)
  applied to the idle GPU, read at start-up and at each fit check.
  HardwareScheduler uses it in place of the fixed USABLE_MB, in every service.
  With nothing published (no host, or no GPU probe), USABLE_MB applies as
  before;
- this machine's fit-check results by model key (model_fit:published), from
  the fit registry, for models on the current GPU, driver and runtime.
  llm_client resolves a local model through them before the static table.

Both are replaced whole on each publish. A value that doesn't parse is
ignored with a warning, never trusted.
"""

import json
import logging
from dataclasses import asdict, dataclass
from typing import Iterable, Optional

from guardian.shared.model_fit.fit_registry import DOES_NOT_FIT, FITS

logger = logging.getLogger(__name__)

BUDGET_KEY = "vram_budget:usable_mb"  # not vram_lock:*, the lock keys' namespace
FITS_KEY = "model_fit:published"
MAX_PLAUSIBLE_MB = 1_000_000  # 1 TB: anything larger is a corrupt value
_TIERS = frozenset({"exclusive", "shared"})


def _text(value) -> Optional[str]:
    if value is None:
        return None
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def publish_usable_mb(redis_client, usable_mb: int) -> None:
    if isinstance(usable_mb, bool) or not isinstance(usable_mb, int):
        raise ValueError(f"usable_mb must be an int, got {usable_mb!r}")
    if not 0 < usable_mb <= MAX_PLAUSIBLE_MB:  # 0 isn't a budget: clear the key instead
        raise ValueError(f"usable_mb {usable_mb} is out of range")
    redis_client.set(BUDGET_KEY, str(usable_mb))


def clear_usable_mb(redis_client) -> None:
    redis_client.delete(BUDGET_KEY)


def published_usable_mb(redis_client) -> Optional[int]:
    """The published budget in MB, or None if none (or an unusable one, 0
    included: every service would treat it as a hard limit) is set."""
    raw = _text(redis_client.get(BUDGET_KEY))
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if not 0 < value <= MAX_PLAUSIBLE_MB:
        logger.warning("ignoring an unusable published VRAM budget %r", raw)
        return None
    return value


@dataclass(frozen=True)
class PublishedFit:
    """One model's fit-check result on this machine, as llm_client needs it."""

    model_key: str
    verdict: str
    reservation_mb: Optional[int] = None
    tier: Optional[str] = None
    suggestion: Optional[str] = None

    def __post_init__(self):
        if not isinstance(self.model_key, str) or not self.model_key:
            raise ValueError("model_key must be a non-empty string")
        if self.verdict == FITS:
            if not isinstance(self.reservation_mb, int) or self.reservation_mb <= 0:
                raise ValueError("a fitting result needs a positive reservation_mb")
            if self.tier not in _TIERS:
                raise ValueError(f"a fitting result needs a tier in {sorted(_TIERS)}")
        elif self.verdict != DOES_NOT_FIT:
            raise ValueError(f"unknown verdict {self.verdict!r}")


def publish_fits(redis_client, fits: Iterable[PublishedFit]) -> None:
    """Replaces every published result with fits, in one transaction."""
    mapping = {f.model_key: json.dumps(asdict(f)) for f in fits}
    pipe = redis_client.pipeline(transaction=True)
    pipe.delete(FITS_KEY)
    if mapping:
        pipe.hset(FITS_KEY, mapping=mapping)
    pipe.execute()


def published_fit(redis_client, model_key: str) -> Optional[PublishedFit]:
    """This machine's published result for model_key, or None."""
    raw = _text(redis_client.hget(FITS_KEY, model_key))
    if raw is None:
        return None
    try:
        fit = PublishedFit(**json.loads(raw))
        if fit.model_key != model_key:
            raise ValueError(f"stored under {model_key!r} but names {fit.model_key!r}")
    except (ValueError, TypeError) as exc:
        logger.warning("ignoring an unusable published fit result for %s: %s", model_key, exc)
        return None
    return fit
