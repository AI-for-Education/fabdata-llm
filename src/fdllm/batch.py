"""Provider batch job support.

``LLMCaller.create_batch()``/``acreate_batch()`` submit a set of requests to a
provider's asynchronous batch endpoint (OpenAI ``/v1/batches``, Anthropic
Message Batches, Gemini Batch API) and return an ``LLMBatch`` handle. Poll with
``status()``/``astatus()``, then collect ordered results with
``results()``/``aresults()``, or block with ``wait()``/``await_completion()``.
``LLMCaller.call_batch()``/``acall_batch()`` wrap the whole flow in one call.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import tempfile
import time
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Any

from .constants import (
    LLM_BATCH_OP_ATTEMPTS,
    LLM_BATCH_POLL_INTERVAL,
    LLM_BATCH_RETRY_WAIT,
)
from .errors import LLMProviderError
from .retry import should_retry
from .llmtypes import (
    LLMBatchRequest,
    LLMBatchResult,
    LLMCaller,
    LLMDocument,
    LLMImage,
    LLMMessage,
)
from .logging_utils import get_logger


def _require_batch_max_tokens(max_tokens):
    """Batch APIs need an explicit token budget: Anthropic rejects requests
    without max_tokens and a null ``max_tokens`` would silently land in
    each request body — refuse it up front, before the submit."""
    if max_tokens is None or max_tokens <= 0:
        raise ValueError(
            "batch mode requires an explicit max_tokens, "
            f"got {max_tokens!r}"
        )


def _retrying(call):
    """Run an idempotent batch operation, retrying transient failures."""
    for i in range(LLM_BATCH_OP_ATTEMPTS):
        try:
            return call()
        except Exception as exc:
            if i == LLM_BATCH_OP_ATTEMPTS - 1 or not should_retry(exc):
                raise
            time.sleep(LLM_BATCH_RETRY_WAIT * (2**i))


async def _aretrying(call):
    """Async ``_retrying``."""
    for i in range(LLM_BATCH_OP_ATTEMPTS):
        try:
            return await call()
        except Exception as exc:
            if i == LLM_BATCH_OP_ATTEMPTS - 1 or not should_retry(exc):
                raise
            await asyncio.sleep(LLM_BATCH_RETRY_WAIT * (2**i))


def _create_batch_safe(create, find_by_tag, tag):
    """Submit ``create``, using ``tag`` to keep a retry idempotent.

    On a retryable error the submit may have landed server-side with the
    response lost; when ``find_by_tag`` finds the job it is adopted
    instead of resubmitting. Without a tag a failure is raised at once —
    an unmarked create cannot be verified and must not be retried.
    """
    for i in range(LLM_BATCH_OP_ATTEMPTS):
        try:
            return create()
        except Exception as exc:
            if tag is None or not should_retry(exc):
                raise
            found = _retrying(find_by_tag)
            if found is not None:
                return found
            if i == LLM_BATCH_OP_ATTEMPTS - 1:
                raise
            time.sleep(LLM_BATCH_RETRY_WAIT * (2**i))


async def _acreate_batch_safe(create, find_by_tag, tag):
    """Async ``_create_batch_safe``."""
    for i in range(LLM_BATCH_OP_ATTEMPTS):
        try:
            return await create()
        except Exception as exc:
            if tag is None or not should_retry(exc):
                raise
            found = await _aretrying(find_by_tag)
            if found is not None:
                return found
            if i == LLM_BATCH_OP_ATTEMPTS - 1:
                raise
            await asyncio.sleep(LLM_BATCH_RETRY_WAIT * (2**i))


class LLMBatchStatus(str, Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


_TERMINAL_STATUSES = frozenset(
    {
        LLMBatchStatus.COMPLETED,
        LLMBatchStatus.FAILED,
        LLMBatchStatus.CANCELLED,
        LLMBatchStatus.EXPIRED,
    }
)


class LLMBatchError(RuntimeError):
    """Results were requested before completion, or the job ended in a
    non-completed terminal state."""


class LLMBatchTimeoutError(TimeoutError):
    """``wait()``/``await_completion()`` gave up before the job finished.

    Carries the ``LLMBatch`` handle — the job keeps running provider-side, so
    callers can ``err.batch.save()`` and re-attach later with ``load_batch()``
    or ``caller.get_batch(err.batch.Id, ...)``.
    """

    def __init__(self, batch: "LLMBatch", status: "LLMBatchStatus", timeout):
        self.batch = batch
        super().__init__(
            f"Batch {batch.Id} still '{status.value}' after {timeout}s"
        )


class LLMBatch(ABC):
    """Handle to a submitted provider batch job.

    ``Requests`` maps ``Custom_Id`` to the submitted ``LLMBatchRequest``, so
    results can be re-ordered and formatted with the request's response schema.
    """

    provider: str | None = None

    def __init__(
        self,
        caller: LLMCaller,
        batch_id: str,
        requests: list[LLMBatchRequest],
        response_schema=None,
    ):
        self.Caller = caller
        self.Id = batch_id
        self.Requests = {req.Custom_Id: req for req in requests}
        self.Response_Schema = response_schema
        self.logger = get_logger(f"batch.{caller.Model.Name or 'unknown'}")

    @abstractmethod
    def status(self) -> LLMBatchStatus:
        """Current job status."""

    @abstractmethod
    async def astatus(self) -> LLMBatchStatus:
        """Async ``status``."""

    @abstractmethod
    def results(self) -> list[LLMBatchResult]:
        """Per-request results in submission order.

        Providers that keep partial output for terminal jobs (e.g. OpenAI)
        return finished results plus synthesized errors for the rest;
        otherwise a completed job is required.
        """

    @abstractmethod
    async def aresults(self) -> list[LLMBatchResult]:
        """Async ``results``."""

    @abstractmethod
    def cancel(self) -> None:
        """Request cancellation of the job."""

    @abstractmethod
    async def acancel(self) -> None:
        """Async ``cancel``."""

    def wait(
        self,
        poll_interval: float | None = None,
        timeout: float | None = None,
    ) -> list[LLMBatchResult]:
        """Poll until a terminal status; returns results on completion."""
        poll_interval = (
            LLM_BATCH_POLL_INTERVAL if poll_interval is None else poll_interval
        )
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            status = self.status()
            if status is LLMBatchStatus.COMPLETED:
                return self.results()
            if status in _TERMINAL_STATUSES:
                raise LLMBatchError(
                    f"Batch {self.Id} ended with status '{status.value}'"
                )
            if deadline is not None and time.monotonic() + poll_interval > deadline:
                raise LLMBatchTimeoutError(self, status, timeout)
            self.logger.debug("batch %s status %s", self.Id, status)
            time.sleep(poll_interval)

    async def await_completion(
        self,
        poll_interval: float | None = None,
        timeout: float | None = None,
    ) -> list[LLMBatchResult]:
        """Async ``wait``."""
        poll_interval = (
            LLM_BATCH_POLL_INTERVAL if poll_interval is None else poll_interval
        )
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            status = await self.astatus()
            if status is LLMBatchStatus.COMPLETED:
                return await self.aresults()
            if status in _TERMINAL_STATUSES:
                raise LLMBatchError(
                    f"Batch {self.Id} ended with status '{status.value}'"
                )
            if deadline is not None and time.monotonic() + poll_interval > deadline:
                raise LLMBatchTimeoutError(self, status, timeout)
            self.logger.debug("batch %s status %s", self.Id, status)
            await asyncio.sleep(poll_interval)

    def _raise_unless_completed(self, status: LLMBatchStatus) -> None:
        if status is not LLMBatchStatus.COMPLETED:
            raise LLMBatchError(
                f"Batch {self.Id} is '{status.value}', results are not available yet"
            )

    def _ordered(self, by_id: dict[str, LLMBatchResult]) -> list[LLMBatchResult]:
        out = []
        for custom_id in self.Requests:
            result = by_id.get(custom_id)
            if result is None:
                result = LLMBatchResult(
                    Custom_Id=custom_id,
                    Error=LLMProviderError(
                        "No result returned for this request",
                        provider=self.provider,
                        model=self.Caller.Model.Name,
                    ),
                )
            out.append(result)
        return out

    def _format_result(self, custom_id: str, output: Any) -> LLMBatchResult:
        try:
            message = self.Caller.format_output(
                output, response_schema=self.Response_Schema
            )
            self.Caller._validate_response_model(message)
            return LLMBatchResult(Custom_Id=custom_id, Message=message)
        except Exception as e:
            return LLMBatchResult(Custom_Id=custom_id, Error=e)

    def save(self, path) -> None:
        """Write everything needed to re-attach to this job, as JSONL.

        Persist the model name, batch id, requests and response schema so a
        later process can recover the handle with ``load_batch(path)``. The
        first line is the job header, then one request per line; the file is
        written to a temporary name and renamed, so a crash mid-save cannot
        leave a truncated file behind.
        """
        path = Path(path)
        header = json.dumps(
            {
                "provider": self.provider,
                "model": self.Caller.Model.Name,
                "batch_id": self.Id,
                "response_schema": _schema_ref(self.Response_Schema),
            }
        )
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        )
        try:
            with tmp as f:
                f.write(header + "\n")
                for req in self.Requests.values():
                    f.write(json.dumps(_request_for_save(req)) + "\n")
            os.replace(tmp.name, path)
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise


def _message_for_save(msg: LLMMessage) -> dict:
    """model_dump minus media payloads — images and documents are recorded
    as descriptors only (url, filename); their bytes are not in the file."""
    d = msg.model_dump(mode="json", exclude={"Images", "Documents"})
    if msg.Images:
        d["Images"] = [
            {"Url": img.Url, "Detail": img.Detail} for img in msg.Images
        ]
    if msg.Documents:
        d["Documents"] = [
            {
                "Path": str(doc.Path_) if doc.Path_ is not None else None,
                "Filename": doc.get_filename(),
            }
            for doc in msg.Documents
        ]
    return d


def _request_for_save(req: LLMBatchRequest) -> dict:
    return {
        "Custom_Id": req.Custom_Id,
        "Messages": [_message_for_save(m) for m in req.Messages],
    }


def _message_from_save(d: dict) -> LLMMessage:
    d = dict(d)
    if d.get("Images"):
        # media bytes are not saved: a URL keeps its reference, an uploaded
        # image degrades to a url-less placeholder
        d["Images"] = [
            LLMImage(Url=i.get("Url"), Detail=i.get("Detail", "low"))
            for i in d["Images"]
        ]
    if d.get("Documents"):
        d["Documents"] = [
            LLMDocument(Filename=doc.get("Filename"))
            for doc in d["Documents"]
        ]
    return LLMMessage(**d)


def _request_from_save(d: dict) -> LLMBatchRequest:
    return LLMBatchRequest(
        Messages=[_message_from_save(m) for m in d["Messages"]],
        Custom_Id=d.get("Custom_Id"),
    )


def _schema_ref(schema) -> str | None:
    if schema is None:
        return None
    return f"{schema.__module__}:{schema.__qualname__}"


def _resolve_schema(ref: str | None):
    if not ref:
        return None
    module_name, _, qualname = ref.partition(":")
    try:
        obj = importlib.import_module(module_name)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        return obj
    except (ImportError, AttributeError) as e:
        get_logger("batch").warning(
            "could not resolve saved response schema %r (%s); "
            "results will be formatted without it",
            ref,
            e,
        )
        return None


def _read_saved(path: Path):
    """``(header, request_dicts)`` from a saved batch file: the job header
    on line 1, one request per line after."""
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    return json.loads(lines[0]), [json.loads(line) for line in lines[1:]]


def load_batch(path, caller: LLMCaller | None = None) -> LLMBatch:
    """Re-attach to a batch job saved with ``LLMBatch.save``.

    If ``caller`` is omitted a caller is constructed for the saved model
    name.
    """
    header, request_dicts = _read_saved(Path(path))
    if caller is None:
        from .helpers import get_caller

        caller = get_caller(header["model"])
    requests = [_request_from_save(r) for r in request_dicts]
    return caller.get_batch(
        header["batch_id"],
        requests,
        response_schema=_resolve_schema(header.get("response_schema")),
    )


# provider batch handles live in fdllm.<provider>.batch, next to the caller;
# resolved lazily since those modules import this one
_PROVIDER_BATCHES = {
    "OpenAIBatch": "fdllm.openai.batch",
    "AnthropicBatch": "fdllm.anthropic.batch",
    "GoogleGenAIBatch": "fdllm.google.batch",
}


def __getattr__(name):
    module_path = _PROVIDER_BATCHES.get(name)
    if module_path is not None:
        return getattr(importlib.import_module(module_path), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

