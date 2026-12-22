"""Anthropic Message Batches job handle: status mapping and result entries."""

from __future__ import annotations

from ..errors import LLMProviderError, provider_error
from ..llmtypes import LLMBatchResult
from ..batch import LLMBatch, LLMBatchStatus, _aretrying, _retrying

_ANTHROPIC_STATUSES = {
    "in_progress": LLMBatchStatus.PENDING,
    "canceling": LLMBatchStatus.PENDING,
    "ended": LLMBatchStatus.COMPLETED,
}

_ANTHROPIC_ERROR_STATUS = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "billing_error": 403,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "timeout_error": 408,
    "rate_limit_error": 429,
    "api_error": 500,
    "overloaded_error": 529,
}


class AnthropicBatch(LLMBatch):
    """Anthropic Message Batches job."""

    provider = "anthropic"

    @property
    def _batches(self):
        return self.Caller.Client.beta.messages.batches

    @property
    def _abatches(self):
        return self.Caller.AClient.beta.messages.batches

    @staticmethod
    def _map_status(processing_status) -> LLMBatchStatus:
        return _ANTHROPIC_STATUSES.get(processing_status, LLMBatchStatus.PENDING)

    def status(self) -> LLMBatchStatus:
        batch = _retrying(lambda: self._batches.retrieve(self.Id))
        return self._map_status(batch.processing_status)

    async def astatus(self) -> LLMBatchStatus:
        batch = await _aretrying(lambda: self._abatches.retrieve(self.Id))
        return self._map_status(batch.processing_status)

    def _result_entry(self, item) -> LLMBatchResult:
        custom_id, result = item.custom_id, item.result
        result_type = getattr(result, "type", None)
        if result_type == "succeeded":
            return self._format_result(custom_id, result.message)
        if result_type == "errored":
            error = getattr(result, "error", None)
            inner = getattr(error, "error", error)
            error_type = getattr(inner, "type", None)
            return LLMBatchResult(
                Custom_Id=custom_id,
                Error=provider_error(
                    getattr(inner, "message", None) or "Batch request errored",
                    code=_ANTHROPIC_ERROR_STATUS.get(error_type),
                    provider=self.provider,
                    model=self.Caller.Model.Name,
                    details={"type": error_type},
                ),
            )
        return LLMBatchResult(
            Custom_Id=custom_id,
            Error=LLMProviderError(
                f"Batch request {result_type}",
                provider=self.provider,
                model=self.Caller.Model.Name,
                retryable=result_type in ("canceled", "expired"),
            ),
        )

    def results(self) -> list[LLMBatchResult]:
        self._raise_unless_completed(self.status())
        by_id = {}
        items = _retrying(lambda: list(self._batches.results(self.Id)))
        for item in items:
            by_id[item.custom_id] = self._result_entry(item)
        return self._ordered(by_id)

    async def aresults(self) -> list[LLMBatchResult]:
        self._raise_unless_completed(await self.astatus())
        by_id = {}

        async def fetch():
            page = await self._abatches.results(self.Id)
            return [item async for item in page]

        for item in await _aretrying(fetch):
            by_id[item.custom_id] = self._result_entry(item)
        return self._ordered(by_id)

    def cancel(self) -> None:
        _retrying(lambda: self._batches.cancel(self.Id))

    async def acancel(self) -> None:
        await _aretrying(lambda: self._abatches.cancel(self.Id))
