"""OpenAI batch job handle: status mapping and JSONL output parsing."""

from __future__ import annotations

import json

from ..errors import InvalidProviderResponse, provider_error
from ..llmtypes import LLMBatchResult
from ..batch import (
    LLMBatch,
    LLMBatchStatus,
    _aretrying,
    _retrying,
    _TERMINAL_STATUSES,
)

_OPENAI_STATUSES = {
    "validating": LLMBatchStatus.PENDING,
    "in_progress": LLMBatchStatus.PENDING,
    "finalizing": LLMBatchStatus.PENDING,
    "cancelling": LLMBatchStatus.PENDING,
    "completed": LLMBatchStatus.COMPLETED,
    "failed": LLMBatchStatus.FAILED,
    "expired": LLMBatchStatus.EXPIRED,
    "cancelled": LLMBatchStatus.CANCELLED,
}

_NON_RETRYABLE_OPENAI_ERROR_CODES = frozenset(
    {
        "invalid_request_error",
        "invalid_prompt",
        "context_length_exceeded",
        "model_not_found",
        "string_above_max_length",
        "content_policy_violation",
        "insufficient_quota",
    }
)


class OpenAIBatch(LLMBatch):
    """OpenAI ``/v1/batches`` job (file-upload input)."""

    provider = "openai"

    def __init__(
        self, caller, batch_id, requests, output_parser, response_schema=None
    ):
        super().__init__(caller, batch_id, requests, response_schema)
        # output_parser validates a result line's body into the SDK response
        # type, e.g. openai.types.chat.ChatCompletion.model_validate
        self._output_parser = output_parser

    @staticmethod
    def _map_status(status) -> LLMBatchStatus:
        return _OPENAI_STATUSES.get(status, LLMBatchStatus.PENDING)

    def status(self) -> LLMBatchStatus:
        batch = _retrying(lambda: self.Caller.Client.batches.retrieve(self.Id))
        return self._map_status(batch.status)

    async def astatus(self) -> LLMBatchStatus:
        batch = await _aretrying(
            lambda: self.Caller.AClient.batches.retrieve(self.Id)
        )
        return self._map_status(batch.status)

    def _file_text(self, file_id: str) -> str:
        content = _retrying(lambda: self.Caller.Client.files.content(file_id))
        return content.text

    async def _afile_text(self, file_id: str) -> str:
        content = await _aretrying(
            lambda: self.Caller.AClient.files.content(file_id)
        )
        return content.text

    def _parse_output_lines(self, text: str) -> dict[str, LLMBatchResult]:
        by_id = {}
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            custom_id = record.get("custom_id")
            if custom_id is None:
                continue
            response = record.get("response") or {}
            status_code = response.get("status_code")
            if status_code == 200:
                try:
                    output = self._output_parser(response.get("body") or {})
                except Exception as e:
                    by_id[custom_id] = LLMBatchResult(
                        Custom_Id=custom_id,
                        Error=InvalidProviderResponse(
                            f"Batch result body did not parse: {e}",
                            provider=self.provider,
                            model=self.Caller.Model.Name,
                        ),
                    )
                else:
                    by_id[custom_id] = self._format_result(custom_id, output)
            else:
                error = (response.get("body") or {}).get("error") or record.get(
                    "error"
                )
                if isinstance(error, dict):
                    message = error.get("message")
                    code = error.get("code")
                else:
                    message, code = str(error), None

                if isinstance(status_code, int):
                    # an HTTP status decides retryability, as in call()
                    retryable = None
                else:
                    # no status: judge by the provider error-code string
                    retryable = (
                        code not in _NON_RETRYABLE_OPENAI_ERROR_CODES
                        if isinstance(code, str)
                        else None
                    )
                by_id[custom_id] = LLMBatchResult(
                    Custom_Id=custom_id,
                    Error=provider_error(
                        message or "Batch request failed",
                        code=status_code if isinstance(status_code, int) else None,
                        retryable=retryable,
                        details={"error_code": code}
                        if isinstance(code, str)
                        else None,
                        provider=self.provider,
                        model=self.Caller.Model.Name,
                    ),
                )
        return by_id

    def _collect(self, output_file_id, error_file_id) -> list[LLMBatchResult]:
        by_id = {}
        if output_file_id:
            by_id.update(
                self._parse_output_lines(self._file_text(output_file_id))
            )
        if error_file_id:
            for cid, res in self._parse_output_lines(
                self._file_text(error_file_id)
            ).items():
                by_id.setdefault(cid, res)
        return self._ordered(by_id)

    async def _acollect(self, output_file_id, error_file_id):
        by_id = {}
        if output_file_id:
            by_id.update(
                self._parse_output_lines(await self._afile_text(output_file_id))
            )
        if error_file_id:
            for cid, res in self._parse_output_lines(
                await self._afile_text(error_file_id)
            ).items():
                by_id.setdefault(cid, res)
        return self._ordered(by_id)

    def results(self) -> list[LLMBatchResult]:
        batch = _retrying(lambda: self.Caller.Client.batches.retrieve(self.Id))
        status = self._map_status(batch.status)
        if status not in _TERMINAL_STATUSES:
            # still running; results are not available yet
            self._raise_unless_completed(status)
        # a terminal job (expired, cancelled, failed) can still have an
        # output file with the requests that finished in time
        return self._collect(batch.output_file_id, batch.error_file_id)

    async def aresults(self) -> list[LLMBatchResult]:
        batch = await _aretrying(
            lambda: self.Caller.AClient.batches.retrieve(self.Id)
        )
        status = self._map_status(batch.status)
        if status not in _TERMINAL_STATUSES:
            # still running; results are not available yet
            self._raise_unless_completed(status)
        return await self._acollect(batch.output_file_id, batch.error_file_id)

    def cancel(self) -> None:
        _retrying(lambda: self.Caller.Client.batches.cancel(self.Id))

    async def acancel(self) -> None:
        await _aretrying(lambda: self.Caller.AClient.batches.cancel(self.Id))
