"""Exceptions for zero-mean normalized cross-correlation (ZNCC) backends."""


class ZNCCError(RuntimeError):
    """Base class for ZNCC backend errors."""

    def __init__(self, *args, code: str = "", detail: dict | None = None) -> None:
        super().__init__(*args)
        self.code = str(code)
        self.detail = dict(detail or {})


class CUDAUnavailableError(ZNCCError):
    """The CUDA backend or its required device or software is unavailable."""


class ZNCCExecutionError(ZNCCError):
    """A ZNCC operation failed or the session cannot accept the request."""


class UnsupportedWorkloadError(ZNCCError):
    """The input, settings, or match results exceed CUDA backend limits."""


class ZNCCInitializationError(ZNCCError):
    """CUDA matching-session initialization failed."""


class ZNCCCapacityError(ZNCCError):
    """The CUDA workload exceeds the allowed shared memory per thread block."""


def failure_code(exc: BaseException) -> str:
    """Return the machine-readable code of a failure, following its causes."""
    seen = 0
    current = exc
    while current is not None and seen < 8:
        code = getattr(current, "code", "")
        if isinstance(code, str) and code:
            return code
        if any(cls.__name__ == "OutOfMemoryError" for cls in type(current).__mro__):
            return "out_of_memory"
        current = current.__cause__ or current.__context__
        seen += 1
    return ""
