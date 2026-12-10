# component: shared_mimo_hub
# role: model_host_errors
# consumes: guardian/shared/vram_scheduler.py
# produces: FitCheckInProgress, FitCheckPending, FitCheckNotFound, ModelNotHosted,
#           ModelRefused, SessionNotFound, ModelLoadFailed, ProcessNotStopped,
#           WeightsNotVerified, WeightsIdentityMissing, WeightsFileUnavailable,
#           WeightsFileChanged, WeightsHashMismatch
# db_role: none

"""Errors the model host raises and llm_client re-raises (HERA-024-SUB-6B).

FitCheckInProgress subclasses VramLockBusy, so a caller that already
degrades on a busy GPU keeps doing so while a fit-check measurement holds it
(HERA-024-SUB-5-BUG-1 D11); the model host's HTTP layer maps it to 409.
"""

from typing import Optional

from guardian.shared.vram_scheduler import VramLockBusy


class FitCheckInProgress(VramLockBusy):
    """A fit-check measurement holds the GPU; local models are unavailable."""


class FitCheckPending(VramLockBusy):
    """The model's estimate is borderline: it isn't served until a queued
    fit-check measurement decides (HERA-024-SUB-5-BUG-1 spec 4.3; the HTTP
    layer answers 503 with Retry-After and the check id)."""

    def __init__(self, model_key: str, check_id: str):
        super().__init__(
            f"{model_key} is waiting for fit check {check_id}: its estimate is borderline, "
            "so it's measured before it's served"
        )
        self.model_key, self.check_id = model_key, check_id


class FitCheckNotFound(KeyError):
    """No fit check with this id on this host."""


class ModelNotHosted(KeyError):
    """The model host isn't configured to serve this model key."""


class ModelRefused(ModelNotHosted):
    """The model is configured, but not served on this machine: the fit
    registry refused it, nothing says it fits, or it's over the machine's
    budget (HERA-024-SUB-5-BUG-1 D14 and D15). reason says which."""

    def __init__(self, model_key: str, reason: str):
        super().__init__(model_key)
        self.model_key, self.reason = model_key, reason

    def __str__(self) -> str:
        return f"{self.model_key}: {self.reason}"


class SessionNotFound(KeyError):
    """No open session with this id: unknown, closed, lapsed or at its
    maximum hold (HERA-024-SUB-6 R7)."""


class ModelLoadFailed(RuntimeError):
    """The runtime process for a model failed to start or become ready."""


class ProcessNotStopped(ModelLoadFailed):
    """A load failed and its process then couldn't be stopped, so it may still
    hold VRAM. Carries the process, so the host can keep its reservation (and
    its PID file) and retry the stop."""

    def __init__(self, message: str, process):
        super().__init__(message)
        self.process = process


class WeightsNotVerified(ModelLoadFailed):
    """The model's file wasn't verified against its declared weights_sha256
    (Phase 3 Q4, weights.py), so no runtime is started on it. reason names
    the failure for logs and the HTTP layer; catch this class for any of
    them. A given reason overrides the class's: HERA core's copy of the
    host's refusal (S8, role_wire). copy and pickle keep the subclass, its
    message and attributes."""

    reason = "verification_failed"

    def __init__(self, model_key: str, detail: str, reason: Optional[str] = None):
        if reason is not None:
            self.reason = reason
        super().__init__(f"{model_key}: weights not verified ({self.reason}): {detail}")
        self.model_key = model_key

    def __reduce__(self):  # the subclasses' __init__ take other arguments
        return (_rebuild, (type(self), self.args, self.__dict__))


def _rebuild(cls, args, state):
    error = cls.__new__(cls, *args)
    error.__dict__.update(state)
    return error


class WeightsIdentityMissing(WeightsNotVerified):
    """The model declares no usable weights_sha256 to verify against."""

    reason = "identity_missing"


class WeightsFileUnavailable(WeightsNotVerified):
    """The model's file is missing, isn't a regular file, or can't be read."""

    reason = "file_unavailable"


class WeightsFileChanged(WeightsNotVerified):
    """The file changed while it was being hashed (still being copied or
    written?): it may verify once it's settled, unlike the other refusals."""

    reason = "verification_failed"


class WeightsHashMismatch(WeightsNotVerified):
    """The file's SHA-256 isn't the declared weights_sha256."""

    reason = "hash_mismatch"

    def __init__(self, model_key: str, path, expected: str, actual: str):
        super().__init__(model_key, f"{path} has SHA-256 {actual}, not the declared {expected}")
        self.expected, self.actual = expected, actual
