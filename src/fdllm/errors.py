"""Typed errors raised when a provider response cannot be turned into an LLMMessage.

Messages and metadata only carry fields that are safe to log (provider, model,
response id, stop reason, block types, token counts), never prompt or completion
text.
"""

from enum import Enum
from typing import Any, Iterable, Mapping, Optional

# Stop reasons meaning the completion budget ran out: resending the same request
# is expected to fail the same way, so these responses are not retried.
LENGTH_STOP_REASONS = frozenset({"max_tokens", "length", "MAX_TOKENS"})

# Stop reasons meaning the provider withheld the output (refusal, safety filter,
# guardrail). Retrying the same request is not expected to help.
CONTENT_FILTER_STOP_REASONS = frozenset(
    {
        # Anthropic
        "refusal",
        # OpenAI / Mistral
        "content_filter",
        # Google
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        # Bedrock
        "guardrail_intervened",
        "content_filtered",
    }
)


def _reason_str(reason: Any) -> Optional[str]:
    if reason is None:
        return None
    if isinstance(reason, Enum):
        reason = reason.value
    return str(reason)


def safe_usage(usage: Any, *fields: str) -> Optional[dict]:
    """Keep only the integer token counts of a provider usage object or dict."""
    if usage is None:
        return None
    if isinstance(usage, Mapping):
        values = {f: usage.get(f) for f in fields}
    else:
        values = {f: getattr(usage, f, None) for f in fields}
    out = {k: v for k, v in values.items() if isinstance(v, int)}
    return out or None


class LLMResponseError(ValueError):
    """Base error for a provider response that could not be formatted.

    Subclasses ValueError so that existing ``except ValueError`` handlers keep
    working. ``retryable`` tells the caller's retry loop whether sending the same
    request again may succeed.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        response_id: Optional[str] = None,
        stop_reason: Any = None,
        block_types: Optional[Iterable[str]] = None,
        usage: Optional[dict] = None,
        details: Optional[Mapping[str, Any]] = None,
        retryable: Optional[bool] = None,
    ):
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.model = model
        self.response_id = response_id
        self.stop_reason = _reason_str(stop_reason)
        self.block_types = list(block_types) if block_types is not None else None
        self.usage = usage
        self.details = (
            {k: _reason_str(v) for k, v in details.items() if v is not None}
            if details
            else None
        )
        self.retryable = self._default_retryable() if retryable is None else retryable

    def _default_retryable(self) -> bool:
        return False

    @property
    def metadata(self) -> dict:
        """Safe-to-log description of the response, without any generated text."""
        fields = dict(
            provider=self.provider,
            model=self.model,
            response_id=self.response_id,
            stop_reason=self.stop_reason,
            block_types=self.block_types,
            usage=self.usage,
            details=self.details,
        )
        out = {k: v for k, v in fields.items() if v is not None}
        out["retryable"] = self.retryable
        return out

    def __str__(self) -> str:
        meta = ", ".join(f"{k}={v!r}" for k, v in self.metadata.items())
        return f"{self.message} ({meta})"


class InvalidProviderResponse(LLMResponseError):
    """The response does not have a shape FDLLM knows how to format."""


class EmptyLLMResponse(LLMResponseError):
    """The response is well formed but contains nothing usable.

    Retryable unless the model stopped because it ran out of tokens.
    """

    def _default_retryable(self) -> bool:
        return self.stop_reason not in LENGTH_STOP_REASONS


class LLMContentFiltered(EmptyLLMResponse):
    """The provider withheld the output (refusal, safety filter, guardrail)."""

    def _default_retryable(self) -> bool:
        return False


def is_retryable_status(code: int) -> bool:
    """HTTP status codes worth re-sending a request for: 408, 409, 429 and 5xx.

    The rule the OpenAI SDK and LiteLLM use.
    """
    return code in (408, 409, 429) or code >= 500


class LLMProviderError(LLMResponseError):
    """The provider reported an error inside a successful (HTTP 200) response.

    E.g. OpenRouter, after it has accepted a request, reports upstream failures
    as an ``error`` object in the body. Retried, since such failures are mostly
    transient; ``details["code"]`` holds the reported code, if any.
    """

    def _default_retryable(self) -> bool:
        return True


class LLMProviderRejected(LLMProviderError):
    """A provider-reported error whose code says a retry will not help (e.g. 401, 402)."""

    def _default_retryable(self) -> bool:
        return False


def provider_error(message: str, code: Any = None, **kwargs) -> LLMProviderError:
    """Build an LLMProviderError, or LLMProviderRejected for a non-retryable code.

    The code is read as an HTTP status code; a missing or non-integer code is retried.
    """
    details = kwargs.pop("details", None) or {}
    code = code if isinstance(code, int) and not isinstance(code, bool) else None
    rejected = code is not None and not is_retryable_status(code)
    error_cls = LLMProviderRejected if rejected else LLMProviderError
    return error_cls(message, details={"code": code, **details}, **kwargs)


class LLMResponseModelNameMismatch(LLMResponseError):
    """The provider response model name does not match the api model name that was sent."""

    def _default_retryable(self) -> bool:
        return False


def empty_response_error(message: str, **kwargs) -> EmptyLLMResponse:
    """Build an EmptyLLMResponse, or LLMContentFiltered if the stop reason says so."""
    stop_reason = _reason_str(kwargs.get("stop_reason"))
    if stop_reason in CONTENT_FILTER_STOP_REASONS:
        return LLMContentFiltered(message, **kwargs)
    return EmptyLLMResponse(message, **kwargs)


def ensure_nonempty(msg, **error_meta):
    """Return ``msg`` unchanged, or raise if it has neither text nor tool calls.

    Whitespace-only text counts as empty. ``error_meta`` should include the stop
    reason, so that a response cut off by the token limit is not retried.
    """
    if not (msg.Message or "").strip() and not msg.ToolCalls:
        raise empty_response_error(
            "Empty response: no text or tool calls", **error_meta
        )
    return msg


def is_retryable_response_error(exc: BaseException) -> bool:
    return isinstance(exc, LLMResponseError) and exc.retryable


def classify_probe_error(exc: BaseException) -> str:
    """Classify a failed read-only probe (e.g. a batch list call) by HTTP
    status into ``"supported"``, ``"unsupported"`` or ``"unknown"``.

    404/405/501 mean the provider has no such route. 400/403 mean the
    request was routed and understood — submitting may still fail for auth
    or quota. 401 means the key was rejected, which on auth-first providers
    happens before routing and says nothing about the route — inconclusive,
    like 5xx and connection errors.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        # google-genai's APIError carries .code instead
        status = getattr(exc, "code", None)
    if not isinstance(status, int) or isinstance(status, bool):
        return "unknown"
    if status in (400, 403):
        return "supported"
    if status in (404, 405, 501):
        return "unsupported"
    return "unknown"
