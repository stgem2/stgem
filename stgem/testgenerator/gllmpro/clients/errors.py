"""Safe request failures shared by transports and the proposal retry owner."""

from __future__ import annotations

import ssl
import urllib.error


_RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}


class LLMRequestError(RuntimeError):
    """A recognized transport failure without a provider message or body."""

    def __init__(self, error_type: str, status_code: int | None = None, retryable: bool = False):
        super().__init__(f"LLM request failed ({error_type})")
        self.error_type = error_type
        self.status_code = status_code
        self.retryable = retryable

    def as_dict(self) -> dict:
        result = {"error_type": self.error_type, "retryable": self.retryable}
        if self.status_code is not None:
            result["status_code"] = self.status_code
        return result


def _causes(error):
    seen = set()
    while isinstance(error, BaseException) and id(error) not in seen:
        seen.add(id(error))
        yield error
        error = error.__cause__


def _certificate_failure(error):
    pending, seen = [error], set()
    while pending:
        cause = pending.pop()
        if not isinstance(cause, BaseException) or id(cause) in seen:
            continue
        seen.add(id(cause))
        if isinstance(cause, ssl.SSLCertVerificationError):
            return True
        if isinstance(cause, ssl.SSLError) and getattr(cause, "reason", None) == "CERTIFICATE_VERIFY_FAILED":
            return True
        pending.append(cause.__cause__)
        if isinstance(cause, urllib.error.URLError):
            pending.append(cause.reason)
    return False


def _http_status(error):
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    if status is None and isinstance(error, urllib.error.HTTPError):
        status = error.code
    return status if type(status) is int and 100 <= status <= 599 else None


def _openai_transport_failure(error):
    try:
        import openai  # type: ignore[import-not-found] # pylint: disable=import-outside-toplevel
    except ImportError:
        return False
    error_types = tuple(
        candidate for name in ("APIConnectionError", "APITimeoutError")
        if isinstance(candidate := getattr(openai, name, None), type)
        and issubclass(candidate, Exception)
    )
    return isinstance(error, error_types)


def normalize_request_error(error: Exception) -> LLMRequestError | None:
    """Classify known request failures, leaving local/programming errors alone."""
    if isinstance(error, LLMRequestError):
        return error
    if _certificate_failure(error):
        return LLMRequestError("SSLCertVerificationError", retryable=False)
    causes = list(_causes(error))
    for cause in causes:
        if isinstance(cause, LLMRequestError):
            return cause
        status = _http_status(cause)
        if status is not None:
            return LLMRequestError(type(cause).__name__, status, status in _RETRYABLE_STATUS_CODES)
    for cause in causes:
        if isinstance(cause, (TimeoutError, ConnectionError, urllib.error.URLError)) or _openai_transport_failure(cause):
            return LLMRequestError(type(cause).__name__, retryable=True)
    return None
