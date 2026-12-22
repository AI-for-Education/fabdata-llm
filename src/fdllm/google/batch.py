"""Gemini Batch API job handle: state mapping and inlined-response results."""

from __future__ import annotations

from ..errors import LLMProviderError, LLMProviderRejected, provider_error
from ..llmtypes import LLMBatchResult
from ..batch import (
    LLMBatch,
    LLMBatchError,
    LLMBatchStatus,
    _aretrying,
    _retrying,
    _TERMINAL_STATUSES,
)


# Gemini's per-request batch errors carry gRPC status codes, not HTTP
# statuses: DEADLINE_EXCEEDED, RESOURCE_EXHAUSTED, ABORTED, INTERNAL and
# UNAVAILABLE are the transient ones
_RETRYABLE_GOOGLE_ERROR_CODES = frozenset({4, 8, 10, 13, 14})


def _google_status(state) -> LLMBatchStatus:
    name = getattr(state, "name", None) or str(state)
    if "SUCCEEDED" in name:
        return LLMBatchStatus.COMPLETED
    if "FAILED" in name:
        return LLMBatchStatus.FAILED
    if "CANCELLED" in name:
        return LLMBatchStatus.CANCELLED
    if "EXPIRED" in name:
        return LLMBatchStatus.EXPIRED
    return LLMBatchStatus.PENDING


class GoogleGenAIBatch(LLMBatch):
    """Gemini Batch API job (inline requests)."""

    provider = "google"

    def _job(self):
        """The last fetched job, refreshed while it is non-terminal.

        ``batches.get`` returns every inlined response once the job is
        done, so a terminal job is cached and reused — it is immutable.
        """
        job = getattr(self, "_last_job", None)
        if job is None or _google_status(job.state) not in _TERMINAL_STATUSES:
            job = _retrying(
                lambda: self.Caller.Client.batches.get(name=self.Id)
            )
            self._last_job = job
        return job

    async def _ajob(self):
        job = getattr(self, "_last_job", None)
        if job is None or _google_status(job.state) not in _TERMINAL_STATUSES:
            job = await _aretrying(
                lambda: self.Caller.Client.aio.batches.get(name=self.Id)
            )
            self._last_job = job
        return job

    def status(self) -> LLMBatchStatus:
        return _google_status(self._job().state)

    async def astatus(self) -> LLMBatchStatus:
        return _google_status((await self._ajob()).state)

    def _request_error(self, error) -> LLMProviderError:
        message = getattr(error, "message", None) or "Batch request failed"
        code = getattr(error, "code", None)
        if isinstance(code, int) and not isinstance(code, bool) and 0 <= code <= 16:
            # a gRPC status code: judge by _RETRYABLE_GOOGLE_ERROR_CODES,
            # not by HTTP-status rules
            cls = (
                LLMProviderError
                if code in _RETRYABLE_GOOGLE_ERROR_CODES
                else LLMProviderRejected
            )
            return cls(
                message,
                details={"code": code},
                provider=self.provider,
                model=self.Caller.Model.Name,
            )
        return provider_error(
            message,
            code=code,
            provider=self.provider,
            model=self.Caller.Model.Name,
        )

    def _collect(self, dest) -> list[LLMBatchResult]:
        inlined = getattr(dest, "inlined_responses", None)
        if inlined is None:
            file_name = getattr(dest, "file_name", None)
            if file_name:
                raise LLMBatchError(
                    f"Batch {self.Id} wrote results to '{file_name}', "
                    "which is not supported; submit with inlined requests"
                )
            # a terminal job with no destination has no results; every
            # request falls back to a retryable "no result" error
            return self._ordered({})
        by_id = {}
        custom_ids = list(self.Requests)
        for i, item in enumerate(inlined):
            key = (getattr(item, "metadata", None) or {}).get("key")
            if key in self.Requests:
                custom_id = key
            else:
                custom_id = custom_ids[i] if i < len(custom_ids) else f"req-{i}"
            error = getattr(item, "error", None)
            if error is not None:
                by_id[custom_id] = LLMBatchResult(
                    Custom_Id=custom_id, Error=self._request_error(error)
                )
            else:
                by_id[custom_id] = self._format_result(
                    custom_id, item.response
                )
        return self._ordered(by_id)

    def results(self) -> list[LLMBatchResult]:
        job = self._job()
        status = _google_status(job.state)
        if status not in _TERMINAL_STATUSES:
            # still running; results are not available yet
            self._raise_unless_completed(status)
        # a terminal job (failed, cancelled, expired) can still hold
        # inlined responses for the requests that finished in time
        return self._collect(getattr(job, "dest", None))

    async def aresults(self) -> list[LLMBatchResult]:
        job = await self._ajob()
        status = _google_status(job.state)
        if status not in _TERMINAL_STATUSES:
            self._raise_unless_completed(status)
        return self._collect(getattr(job, "dest", None))

    def cancel(self) -> None:
        _retrying(lambda: self.Caller.Client.batches.cancel(name=self.Id))

    async def acancel(self) -> None:
        await _aretrying(
            lambda: self.Caller.Client.aio.batches.cancel(name=self.Id)
        )
