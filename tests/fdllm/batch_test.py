"""Tests for provider batch mode (create_batch/call_batch/get_batch,
check_batch_support) for OpenAI, Anthropic and Google GenAI callers,
all with mocked SDK clients.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from fdllm import (
    BatchSupport,
    ClaudeCaller,
    GoogleGenAICaller,
    LLMBatchError,
    LLMBatchRequest,
    LLMBatchResult,
    LLMBatchStatus,
    LLMBatchTimeoutError,
    OpenAICaller,
    load_batch,
)
from fdllm.errors import (
    InvalidProviderResponse,
    LLMProviderError,
    LLMProviderRejected,
    LLMResponseModelNameMismatch,
)
from fdllm.llmtypes import (
    LLMCallArgNames,
    LLMCaller,
    LLMDocument,
    LLMImage,
    LLMMessage,
    OpenAIModelType,
    ResponseValidationMode,
)

DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_CLAUDE_MODEL = "claude-test"
DEFAULT_GEMINI_MODEL = "gemini-test"


class FakeCaller(LLMCaller):
    """LLMCaller whose Func/AFunc echo the first message's content."""

    def __init__(self):
        def func(**kwargs):
            return kwargs["messages"][0]["content"]

        async def afunc(**kwargs):
            return kwargs["messages"][0]["content"]

        super().__init__(
            Model=OpenAIModelType(Name=DEFAULT_OPENAI_MODEL),
            Func=func,
            AFunc=afunc,
            Arg_Names=LLMCallArgNames(
                Model="model", Messages="messages", Max_Tokens="max_tokens"
            ),
            Token_Window=100000,
        )

    def format_message(self, message):
        return {"role": message.Role, "content": message.Message}

    def format_messagelist(self, messagelist):
        return [self.format_message(m) for m in messagelist]

    def format_output(self, output, response_schema=None, latency=None):
        return LLMMessage(Role="assistant", Message=output)

    def tokenize(self, messagelist):
        return [0] * 10


def _msgs(n, prefix="m"):
    return [LLMMessage(Role="user", Message=f"{prefix}{i}") for i in range(n)]


# ===== LLMBatchRequest coercion =====


def test_coerce_batch_requests_assigns_ids():
    caller = FakeCaller()
    reqs = caller._coerce_batch_requests(
        [
            LLMMessage(Role="user", Message="one"),
            [LLMMessage(Role="user", Message="two")],
            LLMBatchRequest(
                Messages=[LLMMessage(Role="user", Message="three")],
                Custom_Id="my-id",
            ),
        ]
    )
    assert [r.Custom_Id for r in reqs] == ["req-0", "req-1", "my-id"]
    # the caller-supplied request object is not mutated
    assert all(len(r.Messages) == 1 for r in reqs)


def test_llmbatch_request_accepts_single_message():
    req = LLMBatchRequest(Messages=LLMMessage(Role="user", Message="hi"))
    assert req.Messages == [LLMMessage(Role="user", Message="hi")]


# ===== create_batch on an unsupported caller =====


def test_create_batch_not_implemented():
    caller = FakeCaller()
    with pytest.raises(NotImplementedError, match="batch"):
        caller.create_batch(_msgs(1))


# ===== check_batch_support live probe =====


def _status_error(status):
    import openai

    return openai.APIStatusError(
        f"status {status}",
        response=httpx.Response(
            status, request=httpx.Request("GET", "http://probe")
        ),
        body=None,
    )


def test_check_batch_support_probe():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.Client = MagicMock()

    caller.Client.batches.list.return_value = object()
    assert caller.check_batch_support() is BatchSupport.SUPPORTED
    caller.Client.batches.list.assert_called_once_with(limit=1)


def test_check_batch_support_classifies_errors():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.Client = MagicMock()

    # provider has no /batches route
    caller.Client.batches.list.side_effect = _status_error(404)
    assert caller.check_batch_support() is BatchSupport.UNSUPPORTED

    # route exists but key lacks permission: still counts as supported
    caller.Client.batches.list.side_effect = _status_error(403)
    assert caller.check_batch_support() is BatchSupport.SUPPORTED

    # a rejected key tells us nothing about the route
    caller.Client.batches.list.side_effect = _status_error(401)
    assert caller.check_batch_support() is BatchSupport.UNKNOWN

    # transient/inconclusive
    caller.Client.batches.list.side_effect = _status_error(503)
    assert caller.check_batch_support() is BatchSupport.UNKNOWN

    caller.Client.batches.list.side_effect = ConnectionError("reset")
    assert caller.check_batch_support() is BatchSupport.UNKNOWN


def test_check_batch_support_unsupported_caller():
    caller = FakeCaller()
    assert caller.check_batch_support() is BatchSupport.UNSUPPORTED


def test_acheck_batch_support_probe():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.AClient = MagicMock()
    caller.AClient.batches.list = AsyncMock(return_value=object())
    assert (
        asyncio.run(caller.acheck_batch_support()) is BatchSupport.SUPPORTED
    )


def test_anthropic_check_batch_support_probe():
    caller = ClaudeCaller(DEFAULT_CLAUDE_MODEL)
    caller.Client = MagicMock()
    caller.Client.beta.messages.batches.list.return_value = object()
    assert caller.check_batch_support() is BatchSupport.SUPPORTED
    caller.Client.beta.messages.batches.list.assert_called_once_with(limit=1)


def test_google_check_batch_support_probe():
    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    assert caller.check_batch_support() is BatchSupport.SUPPORTED
    caller.Client.batches.list.assert_called_once()


# ===== OpenAI provider batch =====


def _openai_completion_body(text="hello", model=DEFAULT_OPENAI_MODEL):
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "total_tokens": 3,
        },
    }


def _mock_openai_client(caller):
    caller.Client = MagicMock()
    return caller.Client


def test_openai_create_batch_uploads_jsonl_and_creates_batch():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.return_value = SimpleNamespace(id="batch_1")

    batch = caller.create_batch(
        [
            LLMMessage(Role="user", Message="one"),
            LLMMessage(Role="user", Message="two"),
        ],
        max_tokens=50,
        temperature=0.2,
    )

    # input file upload
    file_args, file_kwargs = client.files.create.call_args
    name, payload, content_type = file_kwargs["file"]
    assert file_kwargs["purpose"] == "batch"
    lines = payload.decode("utf-8").splitlines()
    assert len(lines) == 2
    rec0, rec1 = (json.loads(l) for l in lines)
    assert rec0["custom_id"] == "req-0"
    assert rec0["url"] == "/v1/chat/completions"
    assert rec0["body"]["model"] == caller.Model.Api_Model_Name
    # call-level settings are shared by every request
    assert rec0["body"]["max_completion_tokens"] == 50
    assert rec0["body"]["temperature"] == 0.2
    assert rec1["custom_id"] == "req-1"
    assert rec1["body"]["max_completion_tokens"] == 50

    # batch create
    _, create_kwargs = client.batches.create.call_args
    assert create_kwargs["input_file_id"] == "file-1"
    assert create_kwargs["endpoint"] == "/v1/chat/completions"
    assert create_kwargs["completion_window"] == "24h"

    assert batch.Id == "batch_1"
    assert set(batch.Requests) == {"req-0", "req-1"}


def test_openai_create_batch_tag():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.return_value = SimpleNamespace(id="batch_1")

    caller.create_batch(_msgs(1), tag="eval-run-42")

    _, create_kwargs = client.batches.create.call_args
    assert create_kwargs["metadata"] == {"tag": "eval-run-42"}
    # the tag must not leak into the request body
    line = json.loads(
        client.files.create.call_args.kwargs["file"][1].decode()
    )
    assert "tag" not in line["body"]
    assert "metadata" not in line["body"]


def test_openai_batch_status_and_results():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.return_value = SimpleNamespace(id="batch_1")

    batch = caller.create_batch(_msgs(2))

    client.batches.retrieve.return_value = SimpleNamespace(
        status="in_progress", output_file_id=None, error_file_id=None
    )
    assert batch.status() is LLMBatchStatus.PENDING

    output_text = "\n".join(
        json.dumps(
            {
                "custom_id": cid,
                "response": {
                    "status_code": 200,
                    "body": _openai_completion_body(text=f"resp-{cid}"),
                },
            }
        )
        for cid in ("req-0", "req-1")
    )
    client.batches.retrieve.return_value = SimpleNamespace(
        status="completed", output_file_id="out-1", error_file_id=None
    )
    client.files.content.return_value = SimpleNamespace(text=output_text)

    results = batch.results()
    assert [r.Custom_Id for r in results] == ["req-0", "req-1"]
    assert [r.Message.Message for r in results] == ["resp-req-0", "resp-req-1"]
    assert results[0].Message.TokensUsed == 3


def test_openai_batch_request_errors_are_results_not_raises():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.return_value = SimpleNamespace(id="batch_1")
    batch = caller.create_batch(_msgs(2))

    output_text = "\n".join(
        [
            json.dumps(
                {
                    "custom_id": "req-0",
                    "response": {
                        "status_code": 200,
                        "body": _openai_completion_body(),
                    },
                }
            ),
            json.dumps(
                {
                    "custom_id": "req-1",
                    "response": {
                        "status_code": 400,
                        "body": {"error": {"message": "bad request"}},
                    },
                }
            ),
        ]
    )
    client.batches.retrieve.return_value = SimpleNamespace(
        status="completed", output_file_id="out-1", error_file_id=None
    )
    client.files.content.return_value = SimpleNamespace(text=output_text)

    results = batch.results()
    assert results[0].Message.Message == "hello"
    assert isinstance(results[1].Error, LLMProviderError)

    # return_exceptions=False raises the first request error
    caller.Client = MagicMock()
    _rerun_openai_completed(caller, output_text)
    with pytest.raises(LLMProviderError):
        caller.call_batch(_msgs(2), poll_interval=0)

    out = caller.call_batch(_msgs(2), poll_interval=0, return_exceptions=True)
    assert isinstance(out[0], LLMMessage)
    assert isinstance(out[1], LLMProviderError)


def _rerun_openai_completed(caller, output_text):
    caller.Client.files.create.return_value = SimpleNamespace(id="file-1")
    caller.Client.batches.create.return_value = SimpleNamespace(id="batch_1")
    caller.Client.batches.retrieve.return_value = SimpleNamespace(
        status="completed", output_file_id="out-1", error_file_id=None
    )
    caller.Client.files.content.return_value = SimpleNamespace(
        text=output_text
    )


def test_openai_call_batch_polls_until_completed():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.return_value = SimpleNamespace(id="batch_1")
    client.batches.retrieve.side_effect = [
        SimpleNamespace(
            status="in_progress", output_file_id=None, error_file_id=None
        ),
        SimpleNamespace(
            status="completed", output_file_id="out-1", error_file_id=None
        ),
        SimpleNamespace(
            status="completed", output_file_id="out-1", error_file_id=None
        ),
    ]
    client.files.content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "custom_id": "req-0",
                "response": {
                    "status_code": 200,
                    "body": _openai_completion_body(),
                },
            }
        )
    )

    out = caller.call_batch(_msgs(1), poll_interval=0)
    assert [m.Message for m in out] == ["hello"]


def test_batch_wait_terminal_failure_and_timeout():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.return_value = SimpleNamespace(id="batch_1")
    batch = caller.create_batch(_msgs(1))

    client.batches.retrieve.return_value = SimpleNamespace(
        status="failed", output_file_id=None, error_file_id=None
    )
    with pytest.raises(LLMBatchError, match="failed"):
        batch.wait(poll_interval=0)

    client.batches.retrieve.return_value = SimpleNamespace(
        status="in_progress", output_file_id=None, error_file_id=None
    )
    with pytest.raises(TimeoutError):
        batch.wait(poll_interval=0.001, timeout=0.01)


def test_batch_timeout_error_carries_handle(tmp_path):
    """A timed-out job keeps running; the error must let callers reattach."""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.return_value = SimpleNamespace(id="batch_1")
    batch = caller.create_batch(_msgs(1))

    client.batches.retrieve.return_value = SimpleNamespace(
        status="in_progress", output_file_id=None, error_file_id=None
    )
    with pytest.raises(LLMBatchTimeoutError) as exc_info:
        caller.call_batch(_msgs(1), poll_interval=0.001, timeout=0.01)

    # still a plain TimeoutError for except-TimeoutError callers, but the
    # handle (id + requests + schema) comes along for save()/get_batch()
    assert isinstance(exc_info.value, TimeoutError)
    assert exc_info.value.batch.Id == "batch_1"

    path = tmp_path / "job.json"
    exc_info.value.batch.save(path)
    loaded = load_batch(path, caller)
    assert loaded.Id == "batch_1"
    assert list(loaded.Requests) == ["req-0"]


def test_abatch_timeout_error_carries_handle():
    caller = _openai_acaller()
    batch = caller.get_batch("batch_1", _msgs(1))
    caller.AClient.batches.retrieve = AsyncMock(
        return_value=SimpleNamespace(
            status="in_progress", output_file_id=None, error_file_id=None
        )
    )
    with pytest.raises(LLMBatchTimeoutError) as exc_info:
        asyncio.run(
            batch.await_completion(poll_interval=0.001, timeout=0.01)
        )
    assert exc_info.value.batch is batch


def test_batch_save_and_load_roundtrip(tmp_path):
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.return_value = SimpleNamespace(id="batch_1")
    batch = caller.create_batch(_msgs(2), response_schema=LLMMessage)

    path = tmp_path / "job.json"
    batch.save(path)
    lines = path.read_text().splitlines()
    header = json.loads(lines[0])
    assert header["model"] == DEFAULT_OPENAI_MODEL
    assert header["batch_id"] == "batch_1"
    assert header["response_schema"] == "fdllm.llmtypes:LLMMessage"
    assert [json.loads(l)["Custom_Id"] for l in lines[1:]] == [
        "req-0",
        "req-1",
    ]

    # re-attach through the saved file; get_caller resolves the model
    loaded = load_batch(path)
    assert loaded.Id == "batch_1"
    assert list(loaded.Requests) == ["req-0", "req-1"]
    assert loaded.Response_Schema is LLMMessage

    # explicit caller works too, and results() functions on the handle
    loaded = load_batch(path, caller)
    loaded.Response_Schema = None  # mocked bodies aren't schema-shaped
    client.batches.retrieve.return_value = SimpleNamespace(
        status="completed", output_file_id="out-1", error_file_id=None
    )
    client.files.content.return_value = SimpleNamespace(
        text="\n".join(
            json.dumps(
                {
                    "custom_id": cid,
                    "response": {
                        "status_code": 200,
                        "body": _openai_completion_body(),
                    },
                }
            )
            for cid in ("req-0", "req-1")
        )
    )
    assert [r.Message.Message for r in loaded.results()] == [
        "hello",
        "hello",
    ]


def test_batch_save_drops_media_payloads(tmp_path):
    """Image/document bytes are not saved; url/filename descriptors are."""
    from PIL import Image

    img_path = tmp_path / "pic.png"
    Image.new("RGB", (64, 64), "blue").save(img_path)
    doc_path = tmp_path / "doc.pdf"
    doc_path.write_bytes(b"real pdf bytes")

    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.return_value = SimpleNamespace(id="batch_1")
    batch = caller.create_batch(
        [
            LLMMessage(
                Role="user",
                Message="look",
                Images=[
                    LLMImage(Img=img_path),
                    LLMImage(Url="https://x/y.png", Detail="high"),
                ],
                Documents=[LLMDocument(Path=doc_path)],
            )
        ]
    )

    path = tmp_path / "job.json"
    batch.save(path)
    saved = path.read_text()
    # descriptors only — no media bytes, not even a file copy
    assert "real pdf bytes" not in saved
    assert len(saved) < 2000

    loaded = load_batch(path, caller)
    msg = loaded.Requests["req-0"].Messages[0]
    assert msg.Message == "look"
    # placeholders keep count/urls/detail; payloads are gone
    assert [i.Img for i in msg.Images] == [None, None]
    assert msg.Images[1].Url == "https://x/y.png"
    assert msg.Images[1].Detail == "high"
    assert msg.Documents[0].Data is None
    assert msg.Documents[0].Filename == "doc.pdf"


def test_batch_save_is_atomic(tmp_path):
    """A failed save leaves neither the target file nor a temp file."""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.return_value = SimpleNamespace(id="batch_1")
    batch = caller.create_batch(_msgs(1))

    path = tmp_path / "job.json"
    with patch("json.dumps", side_effect=[json.dumps({}), TypeError("boom")]):
        with pytest.raises(TypeError):
            batch.save(path)
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_get_batch_reattaches_handle():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.batches.retrieve.return_value = SimpleNamespace(
        status="completed", output_file_id="out-1", error_file_id=None
    )
    client.files.content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "custom_id": "req-0",
                "response": {
                    "status_code": 200,
                    "body": _openai_completion_body(),
                },
            }
        )
    )
    batch = caller.get_batch(
        "batch_stored", [LLMMessage(Role="user", Message="hi")]
    )
    assert batch.Id == "batch_stored"
    assert [r.Message.Message for r in batch.results()] == ["hello"]


@pytest.mark.parametrize("status", ["expired", "cancelled", "failed"])
def test_openai_results_returns_partial_results_on_terminal_status(status):
    """An expired/cancelled/failed job still has an output file for the
    requests that finished; unfinished ones get a retryable error."""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    batch = caller.get_batch("batch_1", _msgs(2))

    client.batches.retrieve.return_value = SimpleNamespace(
        status=status, output_file_id="out-1", error_file_id=None
    )
    client.files.content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "custom_id": "req-0",
                "response": {
                    "status_code": 200,
                    "body": _openai_completion_body(),
                },
            }
        )
    )
    results = batch.results()
    assert results[0].Message.Message == "hello"
    assert isinstance(results[1].Error, LLMProviderError)
    # the request never ran to completion; resubmitting it makes sense
    assert results[1].Error.retryable is True


@pytest.mark.parametrize(
    "status", ["validating", "in_progress", "finalizing", "cancelling"]
)
def test_openai_results_raise_while_pending(status):
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    batch = caller.get_batch("batch_1", _msgs(1))
    client.batches.retrieve.return_value = SimpleNamespace(
        status=status, output_file_id=None, error_file_id=None
    )
    with pytest.raises(LLMBatchError):
        batch.results()


def test_openai_batch_cancel():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.return_value = SimpleNamespace(id="batch_1")
    batch = caller.create_batch(_msgs(1))
    batch.cancel()
    client.batches.cancel.assert_called_once_with("batch_1")


# ===== Anthropic provider batch =====


def _anthropic_message(text="hello"):
    from anthropic.types.beta import BetaMessage, BetaTextBlock, BetaUsage

    return BetaMessage(
        id="msg_1",
        type="message",
        role="assistant",
        content=[BetaTextBlock(type="text", text=text)],
        model="claude-haiku-4-5-20251001",
        stop_reason="end_turn",
        stop_sequence=None,
        usage=BetaUsage(input_tokens=3, output_tokens=4),
    )


def test_anthropic_create_batch_params():
    caller = ClaudeCaller(DEFAULT_CLAUDE_MODEL)
    caller.Client = MagicMock()
    caller.Client.beta.messages.batches.create.return_value = SimpleNamespace(
        id="msgbatch_1"
    )

    batch = caller.create_batch(
        [
            LLMBatchRequest(
                Messages=[
                    LLMMessage(Role="system", Message="sys"),
                    LLMMessage(Role="user", Message="hi"),
                ],
            )
        ],
        max_tokens=123,
    )

    _, kwargs = caller.Client.beta.messages.batches.create.call_args
    requests = kwargs["requests"]
    assert len(requests) == 1
    assert requests[0]["custom_id"] == "req-0"
    params = requests[0]["params"]
    assert params["model"] == "claude-haiku-4-5-20251001"
    assert params["max_tokens"] == 123
    assert params["system"] == "sys"
    assert params["messages"] == [{"role": "user", "content": "hi"}]
    assert batch.Id == "msgbatch_1"


def test_anthropic_create_batch_tag():
    """Anthropic has no batch-level metadata; the tag goes to each
    request's metadata.user_id without stomping an existing one."""
    caller = ClaudeCaller(DEFAULT_CLAUDE_MODEL)
    caller.Client = MagicMock()
    caller.Client.beta.messages.batches.create.return_value = SimpleNamespace(
        id="msgbatch_1"
    )

    caller.create_batch(_msgs(2), tag="eval-run-42")

    _, kwargs = caller.Client.beta.messages.batches.create.call_args
    for req in kwargs["requests"]:
        assert req["params"]["metadata"] == {"user_id": "eval-run-42"}

    # an explicit user_id wins over the tag
    caller.create_batch(
        _msgs(1), tag="tag-user", metadata={"user_id": "explicit"}
    )
    _, kwargs = caller.Client.beta.messages.batches.create.call_args
    assert kwargs["requests"][0]["params"]["metadata"] == {
        "user_id": "explicit"
    }


def test_anthropic_batch_results_succeeded_and_errored():
    caller = ClaudeCaller(DEFAULT_CLAUDE_MODEL)
    caller.Client = MagicMock()
    batches = caller.Client.beta.messages.batches
    batches.create.return_value = SimpleNamespace(id="msgbatch_1")
    batch = caller.create_batch(_msgs(2))

    batches.retrieve.return_value = SimpleNamespace(
        processing_status="in_progress"
    )
    assert batch.status() is LLMBatchStatus.PENDING

    batches.retrieve.return_value = SimpleNamespace(
        processing_status="ended"
    )
    batches.results.return_value = iter(
        [
            SimpleNamespace(
                custom_id="req-1",  # out of order on purpose
                result=SimpleNamespace(
                    type="succeeded", message=_anthropic_message("two")
                ),
            ),
            SimpleNamespace(
                custom_id="req-0",
                result=SimpleNamespace(
                    type="succeeded", message=_anthropic_message("one")
                ),
            ),
            SimpleNamespace(
                custom_id="req-x",
                result=SimpleNamespace(
                    type="errored",
                    error=SimpleNamespace(
                        error=SimpleNamespace(
                            type="invalid_request_error", message="bad"
                        )
                    ),
                ),
            ),
        ]
    )

    results = batch.results()
    # results re-ordered to submission order; extra custom_id ignored
    assert [r.Custom_Id for r in results] == ["req-0", "req-1"]
    assert [r.Message.Message for r in results] == ["one", "two"]
    assert results[0].Message.TokensUsed == 7

    # now include a real errored result for a submitted id
    batches.results.return_value = iter(
        [
            SimpleNamespace(
                custom_id="req-0",
                result=SimpleNamespace(
                    type="errored",
                    error=SimpleNamespace(
                        error=SimpleNamespace(
                            type="invalid_request_error", message="bad"
                        )
                    ),
                ),
            ),
        ]
    )
    results = batch.results()
    assert isinstance(results[0].Error, LLMProviderError)
    # req-1 has no result at all
    assert isinstance(results[1].Error, LLMProviderError)


def test_anthropic_acreate_batch():
    caller = ClaudeCaller(DEFAULT_CLAUDE_MODEL)
    caller.AClient = MagicMock()
    caller.AClient.beta.messages.batches.create = AsyncMock(
        return_value=SimpleNamespace(id="msgbatch_2")
    )

    async def main():
        return await caller.acreate_batch(_msgs(1))

    batch = asyncio.run(main())
    assert batch.Id == "msgbatch_2"


# ===== Google GenAI provider batch =====


def _google_response(text="hello"):
    from google.genai import types

    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model", parts=[types.Part(text=text)]
                ),
                finish_reason=types.FinishReason.STOP,
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=1,
            candidates_token_count=2,
            total_token_count=3,
        ),
        model_version="models/gemini-2.5-flash",
    )


def test_google_create_batch_inlined_requests():
    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    caller.Client.batches.create.return_value = SimpleNamespace(
        name="batches/123"
    )

    batch = caller.create_batch(
        [
            LLMBatchRequest(
                Messages=[LLMMessage(Role="user", Message="hi")],
            )
        ],
        max_tokens=77,
    )

    _, kwargs = caller.Client.batches.create.call_args
    assert kwargs["model"] == caller.Model.Api_Model_Name
    src = kwargs["src"]
    assert len(src) == 1
    req = src[0]
    assert req.metadata == {"key": "req-0"}
    assert req.config.max_output_tokens == 77
    assert req.contents[0].parts[0].text == "hi"
    assert batch.Id == "batches/123"


def test_google_create_batch_tag():
    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    caller.Client.batches.create.return_value = SimpleNamespace(
        name="batches/123"
    )

    # the unified `tag` name maps to the job config's display_name
    caller.create_batch(_msgs(1), tag="eval-run-42")
    _, kwargs = caller.Client.batches.create.call_args
    assert kwargs["config"].display_name == "eval-run-42"

    # native display_name still works and wins over tag
    caller.create_batch(_msgs(1), display_name="native", tag="ignored")
    _, kwargs = caller.Client.batches.create.call_args
    assert kwargs["config"].display_name == "native"


def test_google_batch_results():
    from google.genai import types

    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    caller.Client.batches.create.return_value = SimpleNamespace(
        name="batches/123"
    )
    batch = caller.create_batch(_msgs(2))

    caller.Client.batches.get.return_value = SimpleNamespace(
        state=types.JobState.JOB_STATE_RUNNING, dest=None
    )
    assert batch.status() is LLMBatchStatus.PENDING

    caller.Client.batches.get.return_value = SimpleNamespace(
        state=types.JobState.JOB_STATE_SUCCEEDED,
        dest=SimpleNamespace(
            inlined_responses=[
                types.InlinedResponse(
                    response=_google_response("one"),
                    metadata={"key": "req-0"},
                ),
                types.InlinedResponse(
                    response=None,
                    metadata={"key": "req-1"},
                    error=SimpleNamespace(code=3, message="invalid"),
                ),
            ]
        ),
    )

    results = batch.results()
    assert [r.Custom_Id for r in results] == ["req-0", "req-1"]
    assert results[0].Message.Message == "one"
    assert results[0].Message.TokensUsed == 3
    assert isinstance(results[1].Error, LLMProviderError)


@pytest.mark.parametrize(
    "code, expected_cls, retryable",
    [
        # gRPC codes (0-16): DEADLINE_EXCEEDED, RESOURCE_EXHAUSTED,
        # ABORTED, INTERNAL, UNAVAILABLE are transient
        (4, LLMProviderError, True),
        (8, LLMProviderError, True),
        (10, LLMProviderError, True),
        (13, LLMProviderError, True),
        (14, LLMProviderError, True),
        (3, LLMProviderRejected, False),
        (7, LLMProviderRejected, False),
        # anything else is read as an HTTP status
        (429, LLMProviderError, True),
        (503, LLMProviderError, True),
        (400, LLMProviderRejected, False),
        (None, LLMProviderError, True),
    ],
)
def test_google_batch_error_code_decides_retryable(
    code, expected_cls, retryable
):
    from google.genai import types

    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    caller.Client.batches.create.return_value = SimpleNamespace(
        name="batches/123"
    )
    batch = caller.create_batch(_msgs(1))
    caller.Client.batches.get.return_value = SimpleNamespace(
        state=types.JobState.JOB_STATE_SUCCEEDED,
        dest=SimpleNamespace(
            inlined_responses=[
                types.InlinedResponse(
                    response=None,
                    metadata={"key": "req-0"},
                    error=SimpleNamespace(code=code, message="failed"),
                ),
            ]
        ),
    )
    err = batch.results()[0].Error
    assert type(err) is expected_cls
    assert err.retryable is retryable


def test_google_batch_results_raise_when_not_completed():
    from google.genai import types

    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    caller.Client.batches.create.return_value = SimpleNamespace(
        name="batches/123"
    )
    batch = caller.create_batch(_msgs(1))
    caller.Client.batches.get.return_value = SimpleNamespace(
        state=types.JobState.JOB_STATE_RUNNING, dest=None
    )
    with pytest.raises(LLMBatchError):
        batch.results()


# ===== Duplicate Custom_Id =====


@pytest.mark.parametrize(
    "bad_id",
    ["has space", "has.dot", "has:colon", "bad!", "x" * 65, "", "ünïcode"],
    ids=["space", "dot", "colon", "bang", "too_long", "empty", "unicode"],
)
def test_custom_id_format_enforced(bad_id):
    """A Custom_Id outside ^[a-zA-Z0-9_-]{1,64}$ fails at construction,
    not at batch creation on the provider."""
    with pytest.raises(ValueError, match="Custom_Id"):
        LLMBatchRequest(
            Messages=[LLMMessage(Role="user", Message="hi")],
            Custom_Id=bad_id,
        )


def test_coerce_batch_requests_duplicate_ids_raise():
    caller = FakeCaller()

    with pytest.raises(ValueError, match="Duplicate Custom_Id"):
        caller._coerce_batch_requests(
            [
                LLMBatchRequest(
                    Messages=[LLMMessage(Role="user", Message="a")],
                    Custom_Id="dup",
                ),
                LLMBatchRequest(
                    Messages=[LLMMessage(Role="user", Message="b")],
                    Custom_Id="dup",
                ),
            ]
        )

    # a supplied id can also collide with a generated req-{i}
    with pytest.raises(ValueError, match="Duplicate Custom_Id"):
        caller._coerce_batch_requests(
            [
                LLMBatchRequest(
                    Messages=[LLMMessage(Role="user", Message="a")],
                    Custom_Id="req-2",
                ),
                LLMMessage(Role="user", Message="b"),
                LLMMessage(Role="user", Message="c"),
            ]
        )


# ===== Async batch methods =====


def _async_pager(items):
    async def gen():
        for item in items:
            yield item

    return gen()


def _openai_acaller():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.AClient = MagicMock()
    return caller


def test_openai_abatch_status_results_cancel():
    caller = _openai_acaller()
    batch = caller.get_batch("batch_1", _msgs(2))

    caller.AClient.batches.retrieve = AsyncMock(
        return_value=SimpleNamespace(
            status="in_progress", output_file_id=None, error_file_id=None
        )
    )
    assert asyncio.run(batch.astatus()) is LLMBatchStatus.PENDING

    caller.AClient.batches.retrieve = AsyncMock(
        return_value=SimpleNamespace(
            status="completed", output_file_id="out-1", error_file_id="err-1"
        )
    )
    out_text = "\n".join(
        json.dumps(
            {
                "custom_id": cid,
                "response": {
                    "status_code": 200,
                    "body": _openai_completion_body(text=f"resp-{cid}"),
                },
            }
        )
        for cid in ("req-0", "req-1")
    )
    err_text = "\n".join(
        [
            # mentions req-0 too, but the output-file result must win
            json.dumps(
                {
                    "custom_id": "req-0",
                    "response": {
                        "status_code": 500,
                        "body": {"error": {"message": "should lose"}},
                    },
                }
            ),
            json.dumps(
                {
                    "custom_id": "req-2",
                    "response": {
                        "status_code": 400,
                        "body": {"error": {"message": "req-2 bad"}},
                    },
                }
            ),
        ]
    )
    caller.AClient.files.content = AsyncMock(
        side_effect=lambda fid: SimpleNamespace(
            text=out_text if fid == "out-1" else err_text
        )
    )
    results = asyncio.run(batch.aresults())
    assert [r.Custom_Id for r in results] == ["req-0", "req-1"]
    assert [r.Message.Message for r in results] == [
        "resp-req-0",
        "resp-req-1",
    ]

    caller.AClient.batches.cancel = AsyncMock()
    asyncio.run(batch.acancel())
    caller.AClient.batches.cancel.assert_awaited_once_with("batch_1")


def test_openai_acreate_and_acall_batch():
    caller = _openai_acaller()
    caller.AClient.files.create = AsyncMock(
        return_value=SimpleNamespace(id="file-1")
    )
    caller.AClient.batches.create = AsyncMock(
        return_value=SimpleNamespace(id="batch_1")
    )

    batch = asyncio.run(caller.acreate_batch(_msgs(1)))
    assert batch.Id == "batch_1"

    caller.AClient.batches.retrieve = AsyncMock(
        return_value=SimpleNamespace(
            status="completed", output_file_id="out-1", error_file_id=None
        )
    )
    caller.AClient.files.content = AsyncMock(
        return_value=SimpleNamespace(
            text=json.dumps(
                {
                    "custom_id": "req-0",
                    "response": {
                        "status_code": 200,
                        "body": _openai_completion_body(),
                    },
                }
            )
        )
    )
    out = asyncio.run(caller.acall_batch(_msgs(1), poll_interval=0))
    assert [m.Message for m in out] == ["hello"]


def test_batch_await_completion():
    caller = _openai_acaller()
    batch = caller.get_batch("batch_1", _msgs(1))

    caller.AClient.batches.retrieve = AsyncMock(
        side_effect=[
            SimpleNamespace(
                status="in_progress",
                output_file_id=None,
                error_file_id=None,
            ),
            SimpleNamespace(
                status="completed",
                output_file_id="out-1",
                error_file_id=None,
            ),
            SimpleNamespace(
                status="completed",
                output_file_id="out-1",
                error_file_id=None,
            ),
        ]
    )
    caller.AClient.files.content = AsyncMock(
        return_value=SimpleNamespace(
            text=json.dumps(
                {
                    "custom_id": "req-0",
                    "response": {
                        "status_code": 200,
                        "body": _openai_completion_body(),
                    },
                }
            )
        )
    )
    results = asyncio.run(batch.await_completion(poll_interval=0))
    assert [r.Message.Message for r in results] == ["hello"]


def test_batch_await_completion_failure_and_timeout():
    caller = _openai_acaller()
    batch = caller.get_batch("batch_1", _msgs(1))

    caller.AClient.batches.retrieve = AsyncMock(
        return_value=SimpleNamespace(
            status="expired", output_file_id=None, error_file_id=None
        )
    )
    with pytest.raises(LLMBatchError, match="expired"):
        asyncio.run(batch.await_completion(poll_interval=0))

    caller.AClient.batches.retrieve = AsyncMock(
        return_value=SimpleNamespace(
            status="in_progress", output_file_id=None, error_file_id=None
        )
    )
    with pytest.raises(TimeoutError):
        asyncio.run(
            batch.await_completion(poll_interval=0.001, timeout=0.01)
        )


def test_anthropic_abatch_status_results_cancel():
    caller = ClaudeCaller(DEFAULT_CLAUDE_MODEL)
    caller.Client = MagicMock()
    caller.AClient = MagicMock()
    batch = caller.get_batch("msgbatch_1", _msgs(2))

    caller.AClient.beta.messages.batches.retrieve = AsyncMock(
        return_value=SimpleNamespace(processing_status="ended")
    )
    assert asyncio.run(batch.astatus()) is LLMBatchStatus.COMPLETED

    caller.AClient.beta.messages.batches.results = AsyncMock(
        return_value=_async_pager(
            [
                SimpleNamespace(
                    custom_id="req-1",
                    result=SimpleNamespace(
                        type="succeeded",
                        message=_anthropic_message("two"),
                    ),
                ),
                SimpleNamespace(
                    custom_id="req-0",
                    result=SimpleNamespace(
                        type="succeeded",
                        message=_anthropic_message("one"),
                    ),
                ),
            ]
        )
    )
    results = asyncio.run(batch.aresults())
    assert [r.Custom_Id for r in results] == ["req-0", "req-1"]
    assert [r.Message.Message for r in results] == ["one", "two"]

    caller.Client.beta.messages.batches.cancel = MagicMock()
    batch.cancel()
    caller.Client.beta.messages.batches.cancel.assert_called_once_with(
        "msgbatch_1"
    )
    caller.AClient.beta.messages.batches.cancel = AsyncMock()
    asyncio.run(batch.acancel())
    caller.AClient.beta.messages.batches.cancel.assert_awaited_once_with(
        "msgbatch_1"
    )


def test_google_abatch_status_results_cancel():
    from google.genai import types

    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    batch = caller.get_batch("batches/123", _msgs(1))

    caller.Client.aio.batches.get = AsyncMock(
        return_value=SimpleNamespace(
            state=types.JobState.JOB_STATE_SUCCEEDED,
            dest=SimpleNamespace(
                inlined_responses=[
                    types.InlinedResponse(
                        response=_google_response("hello"),
                        metadata={"key": "req-0"},
                    )
                ]
            ),
        )
    )
    assert asyncio.run(batch.astatus()) is LLMBatchStatus.COMPLETED
    results = asyncio.run(batch.aresults())
    assert [r.Message.Message for r in results] == ["hello"]

    caller.Client.batches.cancel = MagicMock()
    batch.cancel()
    caller.Client.batches.cancel.assert_called_once_with(name="batches/123")
    caller.Client.aio.batches.cancel = AsyncMock()
    asyncio.run(batch.acancel())
    caller.Client.aio.batches.cancel.assert_awaited_once_with(
        name="batches/123"
    )


def test_google_acreate_batch():
    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    caller.Client.aio.batches.create = AsyncMock(
        return_value=SimpleNamespace(name="batches/9")
    )
    batch = asyncio.run(caller.acreate_batch(_msgs(1)))
    assert batch.Id == "batches/9"


# ===== OpenAI output-line parsing edge cases =====


def test_openai_parse_output_lines_skips_bad_records():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.Client = MagicMock()
    batch = caller.get_batch("batch_1", _msgs(2))

    text = "\n".join(
        [
            "",
            "   ",
            # record without custom_id is ignored
            json.dumps({"response": {"status_code": 200, "body": {}}}),
            json.dumps(
                {
                    "custom_id": "req-0",
                    "response": {
                        "status_code": 200,
                        "body": _openai_completion_body(),
                    },
                }
            ),
        ]
    )
    by_id = batch._parse_output_lines(text)
    assert list(by_id) == ["req-0"]
    assert by_id["req-0"].Message.Message == "hello"


def test_openai_parse_output_lines_error_shapes():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.Client = MagicMock()
    batch = caller.get_batch("batch_1", _msgs(4))

    text = "\n".join(
        [
            # missing status_code, error nested in body
            json.dumps(
                {
                    "custom_id": "req-0",
                    "response": {
                        "body": {"error": {"message": "nested bad"}}
                    },
                }
            ),
            # error stored at the record level as a plain string
            json.dumps({"custom_id": "req-1", "error": "record bad"}),
            # status 200 but the body fails output parsing
            json.dumps(
                {
                    "custom_id": "req-2",
                    "response": {"status_code": 200, "body": {}},
                }
            ),
            # response key entirely absent
            json.dumps({"custom_id": "req-3"}),
        ]
    )
    by_id = batch._parse_output_lines(text)

    assert isinstance(by_id["req-0"].Error, LLMProviderError)
    assert "nested bad" in str(by_id["req-0"].Error)

    assert isinstance(by_id["req-1"].Error, LLMProviderError)
    assert "record bad" in str(by_id["req-1"].Error)

    assert by_id["req-2"].Message is None
    assert isinstance(by_id["req-2"].Error, InvalidProviderResponse)
    assert by_id["req-2"].Error.retryable is False

    assert isinstance(by_id["req-3"].Error, LLMProviderError)


@pytest.mark.parametrize(
    "code, expected_cls, retryable",
    [
        ("batch_expired", LLMProviderError, True),
        ("batch_cancelled", LLMProviderError, True),
        ("server_error", LLMProviderError, True),
        ("rate_limit_exceeded", LLMProviderError, True),
        ("invalid_prompt", LLMProviderError, False),
        ("invalid_request_error", LLMProviderError, False),
        ("context_length_exceeded", LLMProviderError, False),
        ("insufficient_quota", LLMProviderError, False),
    ],
)
def test_openai_error_line_code_decides_retryable(code, expected_cls, retryable):
    """Error lines without a status code are judged by error.code."""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.Client = MagicMock()
    batch = caller.get_batch("batch_1", _msgs(1))

    text = json.dumps(
        {
            "custom_id": "req-0",
            "response": {"status_code": None, "body": None},
            "error": {"code": code, "message": "failed"},
        }
    )
    err = batch._parse_output_lines(text)["req-0"].Error
    assert type(err) is expected_cls
    assert err.retryable is retryable


@pytest.mark.parametrize(
    "status_code, expected_cls, retryable",
    [(429, LLMProviderError, True), (503, LLMProviderError, True), (400, LLMProviderRejected, False)],
)
def test_openai_error_line_status_code_decides_retryable(
    status_code, expected_cls, retryable
):
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.Client = MagicMock()
    batch = caller.get_batch("batch_1", _msgs(1))

    text = json.dumps(
        {
            "custom_id": "req-0",
            "response": {
                "status_code": status_code,
                "body": {"error": {"message": "failed"}},
            },
        }
    )
    err = batch._parse_output_lines(text)["req-0"].Error
    assert type(err) is expected_cls
    assert err.retryable is retryable


@pytest.mark.parametrize(
    "status_code, code, expected_cls, retryable",
    [
        # status wins: an unlisted code must not resurrect a dead request
        (400, "server_error", LLMProviderRejected, False),
        # and a permanent-looking code must not veto a retryable status
        (500, "invalid_prompt", LLMProviderError, True),
    ],
)
def test_openai_error_line_status_beats_code(
    status_code, code, expected_cls, retryable
):
    """When a line has both an HTTP status and an error code, the status
    decides retryability — the code is only a fallback."""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.Client = MagicMock()
    batch = caller.get_batch("batch_1", _msgs(1))

    text = json.dumps(
        {
            "custom_id": "req-0",
            "response": {"status_code": status_code},
            "error": {"code": code, "message": "failed"},
        }
    )
    err = batch._parse_output_lines(text)["req-0"].Error
    assert type(err) is expected_cls
    assert err.retryable is retryable


def test_batch_result_model_mismatch_becomes_error():
    """call() runs _validate_response_model; batch results get the same check."""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.response_model_validation_mode = ResponseValidationMode.STRICT
    client = _mock_openai_client(caller)
    batch = caller.get_batch("batch_1", _msgs(2))

    client.batches.retrieve.return_value = SimpleNamespace(
        status="completed", output_file_id="out-1", error_file_id=None
    )
    client.files.content.return_value = SimpleNamespace(
        text="\n".join(
            [
                json.dumps(
                    {
                        "custom_id": "req-0",
                        "response": {
                            "status_code": 200,
                            "body": _openai_completion_body(
                                model=caller.Model.Api_Model_Name
                            ),
                        },
                    }
                ),
                json.dumps(
                    {
                        "custom_id": "req-1",
                        "response": {
                            "status_code": 200,
                            "body": _openai_completion_body(
                                text="served by another model",
                                model="some-other-model",
                            ),
                        },
                    }
                ),
            ]
        )
    )
    results = batch.results()
    assert results[0].Message.Message == "hello"
    assert results[1].Message is None
    assert isinstance(results[1].Error, LLMResponseModelNameMismatch)


def test_batch_result_model_mismatch_allowed_by_mode():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)  # ALLOW_ALL default
    client = _mock_openai_client(caller)
    batch = caller.get_batch("batch_1", _msgs(1))
    client.batches.retrieve.return_value = SimpleNamespace(
        status="completed", output_file_id="out-1", error_file_id=None
    )
    client.files.content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "custom_id": "req-0",
                "response": {
                    "status_code": 200,
                    "body": _openai_completion_body(model="some-other-model"),
                },
            }
        )
    )
    assert batch.results()[0].Message.Message == "hello"


def test_format_output_failure_becomes_error_result():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    batch = caller.get_batch("batch_1", _msgs(1))

    client.batches.retrieve.return_value = SimpleNamespace(
        status="completed", output_file_id="out-1", error_file_id=None
    )
    client.files.content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "custom_id": "req-0",
                "response": {
                    "status_code": 200,
                    "body": _openai_completion_body(),
                },
            }
        )
    )
    with patch.object(
        OpenAICaller, "format_output", side_effect=RuntimeError("fmt broke")
    ):
        results = batch.results()
    assert results[0].Message is None
    assert isinstance(results[0].Error, RuntimeError)


def test_openai_batch_collect_merges_error_file():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    batch = caller.get_batch("batch_1", _msgs(2))

    out_text = json.dumps(
        {
            "custom_id": "req-0",
            "response": {
                "status_code": 200,
                "body": _openai_completion_body(),
            },
        }
    )
    # the error file also mentions req-0; the output result must win
    err_text = "\n".join(
        [
            json.dumps(
                {
                    "custom_id": "req-0",
                    "response": {
                        "status_code": 500,
                        "body": {"error": {"message": "should lose"}},
                    },
                }
            ),
            json.dumps(
                {
                    "custom_id": "req-1",
                    "response": {
                        "status_code": 400,
                        "body": {"error": {"message": "req-1 bad"}},
                    },
                }
            ),
        ]
    )
    client.batches.retrieve.return_value = SimpleNamespace(
        status="completed", output_file_id="out-1", error_file_id="err-1"
    )
    client.files.content.side_effect = lambda fid: SimpleNamespace(
        text=out_text if fid == "out-1" else err_text
    )

    results = batch.results()
    assert results[0].Message.Message == "hello"
    assert isinstance(results[1].Error, LLMProviderError)
    assert "req-1 bad" in str(results[1].Error)


# ===== Anthropic expired/canceled results =====


def test_anthropic_batch_results_expired_and_canceled():
    caller = ClaudeCaller(DEFAULT_CLAUDE_MODEL)
    caller.Client = MagicMock()
    batch = caller.get_batch("msgbatch_1", _msgs(2))

    caller.Client.beta.messages.batches.retrieve.return_value = (
        SimpleNamespace(processing_status="ended")
    )
    caller.Client.beta.messages.batches.results.return_value = iter(
        [
            SimpleNamespace(
                custom_id="req-0",
                result=SimpleNamespace(type="expired"),
            ),
            SimpleNamespace(
                custom_id="req-1",
                result=SimpleNamespace(type="canceled"),
            ),
        ]
    )
    results = batch.results()
    assert isinstance(results[0].Error, LLMProviderError)
    # expired requests may be worth resubmitting
    assert results[0].Error.retryable is True
    assert isinstance(results[1].Error, LLMProviderError)
    # resending a canceled request is harmless
    assert results[1].Error.retryable is True


@pytest.mark.parametrize(
    "error_type, retryable",
    [
        ("overloaded_error", True),
        ("api_error", True),
        ("rate_limit_error", True),
        ("timeout_error", True),
        ("invalid_request_error", False),
        ("authentication_error", False),
        ("permission_error", False),
        ("not_found_error", False),
        (None, True),
    ],
)
def test_anthropic_errored_retryable_depends_on_type(error_type, retryable):
    caller = ClaudeCaller(DEFAULT_CLAUDE_MODEL)
    caller.Client = MagicMock()
    batch = caller.get_batch("msgbatch_1", _msgs(1))

    caller.Client.beta.messages.batches.retrieve.return_value = (
        SimpleNamespace(processing_status="ended")
    )
    caller.Client.beta.messages.batches.results.return_value = iter(
        [
            SimpleNamespace(
                custom_id="req-0",
                result=SimpleNamespace(
                    type="errored",
                    error=SimpleNamespace(
                        error=SimpleNamespace(type=error_type, message="bad")
                    ),
                ),
            ),
        ]
    )
    err = batch.results()[0].Error
    assert isinstance(err, LLMProviderError)
    assert err.retryable is retryable
    if error_type is not None:
        assert err.details["type"] == error_type


# ===== Google status mapping and result edge cases =====


def test_google_status_mapping():
    from google.genai import types

    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    batch = caller.get_batch("batches/123", _msgs(1))

    cases = [
        (types.JobState.JOB_STATE_QUEUED, LLMBatchStatus.PENDING),
        (types.JobState.JOB_STATE_FAILED, LLMBatchStatus.FAILED),
        (types.JobState.JOB_STATE_CANCELLED, LLMBatchStatus.CANCELLED),
        (types.JobState.JOB_STATE_EXPIRED, LLMBatchStatus.EXPIRED),
    ]
    for state, expected in cases:
        caller.Client.batches.get.return_value = SimpleNamespace(
            state=state, dest=None
        )
        # a fresh handle each time: a terminal job is cached (immutable)
        batch = caller.get_batch("batches/123", _msgs(1))
        assert batch.status() is expected


@pytest.mark.parametrize(
    "state",
    [
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
    ],
)
def test_google_results_returns_partial_results_on_terminal_state(state):
    """A terminal job can still hold inlined responses for the requests
    that finished; unfinished ones get a retryable error."""
    from google.genai import types

    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    batch = caller.get_batch("batches/123", _msgs(2))

    caller.Client.batches.get.return_value = SimpleNamespace(
        state=types.JobState[state],
        dest=SimpleNamespace(
            inlined_responses=[
                types.InlinedResponse(
                    response=_google_response("done"),
                    metadata={"key": "req-0"},
                ),
            ]
        ),
    )
    results = batch.results()
    assert results[0].Message.Message == "done"
    assert isinstance(results[1].Error, LLMProviderError)
    assert results[1].Error.retryable is True


def test_google_results_all_errors_when_no_dest():
    """A failed job with no destination yields retryable errors, not a raise."""
    from google.genai import types

    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    batch = caller.get_batch("batches/123", _msgs(2))
    caller.Client.batches.get.return_value = SimpleNamespace(
        state=types.JobState.JOB_STATE_FAILED, dest=None
    )
    results = batch.results()
    assert all(isinstance(r.Error, LLMProviderError) for r in results)
    assert all(r.Error.retryable is True for r in results)


def test_google_batch_results_raise_for_file_dest():
    from google.genai import types

    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    batch = caller.get_batch("batches/123", _msgs(1))
    caller.Client.batches.get.return_value = SimpleNamespace(
        state=types.JobState.JOB_STATE_SUCCEEDED,
        dest=SimpleNamespace(
            inlined_responses=None, file_name="files/results-1"
        ),
    )
    with pytest.raises(LLMBatchError, match="not supported"):
        batch.results()


def test_google_batch_results_index_fallback():
    from google.genai import types

    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    batch = caller.get_batch("batches/123", _msgs(2))
    caller.Client.batches.get.return_value = SimpleNamespace(
        state=types.JobState.JOB_STATE_SUCCEEDED,
        dest=SimpleNamespace(
            inlined_responses=[
                # metadata key doesn't match any submitted Custom_Id:
                # the result is matched back by position instead
                types.InlinedResponse(
                    response=_google_response("one"),
                    metadata={"key": "provider-key"},
                ),
                types.InlinedResponse(
                    response=_google_response("two"),
                    metadata=None,
                ),
            ]
        ),
    )
    results = batch.results()
    assert [r.Custom_Id for r in results] == ["req-0", "req-1"]
    assert [r.Message.Message for r in results] == ["one", "two"]


# ===== save/load edge cases =====


def test_save_and_load_batch_without_schema(tmp_path):
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.return_value = SimpleNamespace(id="batch_1")
    batch = caller.create_batch(_msgs(1))

    path = tmp_path / "job.json"
    batch.save(path)
    assert json.loads(path.read_text().splitlines()[0])[
        "response_schema"
    ] is None

    loaded = load_batch(path, caller)
    assert loaded.Id == "batch_1"
    assert loaded.Response_Schema is None


def test_load_batch_unresolvable_schema(tmp_path, caplog):
    path = tmp_path / "job.json"
    path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "provider": "openai",
                        "model": DEFAULT_OPENAI_MODEL,
                        "batch_id": "batch_9",
                        "response_schema": "no_such_module:Missing",
                    }
                ),
                json.dumps(
                    {
                        "Messages": [{"Role": "user", "Message": "hi"}],
                        "Custom_Id": "req-0",
                    }
                ),
            ]
        )
    )
    loaded = load_batch(path, OpenAICaller(DEFAULT_OPENAI_MODEL))
    assert loaded.Response_Schema is None
    assert "could not resolve saved response schema" in caplog.text


class _AsyncIter:
    """Minimal async pager for mocked aio list calls."""

    def __init__(self, items):
        self._items = items

    def __aiter__(self):
        async def gen():
            for i in self._items:
                yield i

        return gen()


def _openai_batch_handle():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.return_value = SimpleNamespace(id="batch_1")
    return caller, client, caller.create_batch(_msgs(1))


def test_batch_status_retries_transient_errors():
    """Status checks retry connection/5xx errors instead of failing."""
    caller, client, batch = _openai_batch_handle()
    client.batches.retrieve.side_effect = [
        httpx.ConnectError("lost"),
        SimpleNamespace(status="completed"),
    ]
    with patch("time.sleep"):
        assert batch.status() is LLMBatchStatus.COMPLETED
    assert client.batches.retrieve.call_count == 2

    # a non-retryable error is not retried
    client.batches.retrieve.side_effect = _status_error(400)
    with pytest.raises(Exception):
        batch.status()
    assert client.batches.retrieve.call_count == 3


def test_batch_cancel_retries_transient_errors():
    _, client, batch = _openai_batch_handle()
    client.batches.cancel.side_effect = [httpx.ConnectError("lost"), None]
    with patch("time.sleep"):
        batch.cancel()
    assert client.batches.cancel.call_count == 2


def test_batch_results_retries_file_download():
    _, client, batch = _openai_batch_handle()
    client.batches.retrieve.return_value = SimpleNamespace(
        status="completed", output_file_id="out-1", error_file_id=None
    )
    client.files.content.side_effect = [
        httpx.ConnectError("lost"),
        SimpleNamespace(text=""),
    ]
    with patch("time.sleep"):
        results = batch.results()
    assert len(results) == 1
    assert client.files.content.call_count == 2


def test_openai_create_batch_adopts_tagged_batch():
    """A lost create response: the tagged batch is found via list
    instead of resubmitting (which would double-bill)."""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.side_effect = httpx.ConnectError("lost")
    client.batches.list.return_value = iter(
        [SimpleNamespace(id="batch_found", metadata={"tag": "run-1"})]
    )

    batch = caller.create_batch(_msgs(1), tag="run-1")

    assert batch.Id == "batch_found"
    client.batches.create.assert_called_once()


def test_openai_create_batch_resubmits_when_tag_not_found():
    """List shows nothing tagged: the submit never landed, so retry."""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.side_effect = [
        httpx.ConnectError("lost"),
        SimpleNamespace(id="batch_new"),
    ]
    client.batches.list.return_value = iter(
        [SimpleNamespace(id="other", metadata={"tag": "different"})]
    )

    with patch("time.sleep"):
        batch = caller.create_batch(_msgs(1), tag="run-1")

    assert batch.Id == "batch_new"
    assert client.batches.create.call_count == 2


def test_openai_create_batch_without_tag_is_not_retried():
    """An unmarked create cannot be verified — do not blind-retry."""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.side_effect = httpx.ConnectError("lost")

    with pytest.raises(httpx.ConnectError):
        caller.create_batch(_msgs(1))

    client.batches.create.assert_called_once()
    client.batches.list.assert_not_called()


def test_openai_create_batch_unretryable_error_raises():
    """A 400 on create fails immediately, tagged or not."""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.batches.create.side_effect = _status_error(400)

    with pytest.raises(Exception):
        caller.create_batch(_msgs(1), tag="run-1")

    client.batches.list.assert_not_called()


def test_anthropic_create_batch_is_not_retried():
    """Anthropic batches have no tag channel — a failed create cannot
    be verified, so it is not retried."""
    caller = ClaudeCaller(DEFAULT_CLAUDE_MODEL)
    caller.Client = MagicMock()
    caller.Client.beta.messages.batches.create.side_effect = (
        httpx.ConnectError("lost")
    )

    with pytest.raises(httpx.ConnectError):
        caller.create_batch(_msgs(1), tag="run-1")

    caller.Client.beta.messages.batches.create.assert_called_once()


def test_google_create_batch_adopts_tagged_job():
    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    caller.Client.batches.create.side_effect = httpx.ConnectError("lost")
    caller.Client.batches.list.return_value = iter(
        [SimpleNamespace(name="batches/9", display_name="run-1")]
    )

    batch = caller.create_batch(_msgs(1), tag="run-1")

    assert batch.Id == "batches/9"
    caller.Client.batches.create.assert_called_once()


def test_acreate_batch_adopts_tagged_batch():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    client = _mock_openai_client(caller)
    caller.AClient = MagicMock()
    caller.AClient.files.create = AsyncMock(
        return_value=SimpleNamespace(id="file-1")
    )
    caller.AClient.batches.create = AsyncMock(
        side_effect=httpx.ConnectError("lost")
    )
    caller.AClient.batches.list = MagicMock(
        return_value=_AsyncIter(
            [SimpleNamespace(id="batch_found", metadata={"tag": "run-1"})]
        )
    )

    batch = asyncio.run(caller.acreate_batch(_msgs(1), tag="run-1"))

    assert batch.Id == "batch_found"
    caller.AClient.batches.create.assert_called_once()


def test_astatus_retries_transient_errors():
    caller, client, batch = _openai_batch_handle()
    caller.AClient = MagicMock()
    caller.AClient.batches.retrieve = AsyncMock(
        side_effect=[
            httpx.ConnectError("lost"),
            SimpleNamespace(status="completed"),
        ]
    )
    with patch("asyncio.sleep", new_callable=AsyncMock):
        assert asyncio.run(batch.astatus()) is LLMBatchStatus.COMPLETED
    assert caller.AClient.batches.retrieve.call_count == 2


@pytest.mark.parametrize(
    "caller",
    [
        OpenAICaller(DEFAULT_OPENAI_MODEL),
        ClaudeCaller(DEFAULT_CLAUDE_MODEL),
        GoogleGenAICaller(DEFAULT_GEMINI_MODEL),
    ],
    ids=["openai", "anthropic", "google"],
)
@pytest.mark.parametrize("bad_tokens", [None, 0, -1], ids=["none", "zero", "neg"])
def test_create_batch_requires_max_tokens(caller, bad_tokens):
    """max_tokens must be explicit in batch mode — a null lands in each
    request body and fails provider-side instead of up front."""
    with pytest.raises(ValueError, match="max_tokens"):
        caller.create_batch(_msgs(1), max_tokens=bad_tokens)
    with pytest.raises(ValueError, match="max_tokens"):
        asyncio.run(caller.acreate_batch(_msgs(1), max_tokens=bad_tokens))


def test_openai_create_batch_limits(monkeypatch):
    """OpenAI refuses >50k requests or a >200 MB input file up front."""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    _mock_openai_client(caller)
    monkeypatch.setattr("fdllm.openai.caller.LLM_BATCH_OPENAI_MAX_REQUESTS", 2)
    with pytest.raises(ValueError, match="requests"):
        caller.create_batch(_msgs(3))

    monkeypatch.setattr("fdllm.openai.caller.LLM_BATCH_OPENAI_MAX_BYTES", 100)
    with pytest.raises(ValueError, match="exceeds"):
        caller.create_batch(_msgs(1))


def test_anthropic_create_batch_limits(monkeypatch):
    caller = ClaudeCaller(DEFAULT_CLAUDE_MODEL)
    caller.Client = MagicMock()
    monkeypatch.setattr(
        "fdllm.anthropic.caller.LLM_BATCH_ANTHROPIC_MAX_REQUESTS", 1
    )
    with pytest.raises(ValueError, match="requests"):
        caller.create_batch(_msgs(2))

    monkeypatch.setattr(
        "fdllm.anthropic.caller.LLM_BATCH_ANTHROPIC_MAX_BYTES", 10
    )
    with pytest.raises(ValueError, match="exceeds"):
        caller.create_batch(_msgs(1))


def test_google_create_batch_inline_size_limit(monkeypatch):
    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    monkeypatch.setattr(
        "fdllm.google.caller.LLM_BATCH_GEMINI_MAX_INLINE_BYTES", 10
    )
    with pytest.raises(ValueError, match="inlined"):
        caller.create_batch(_msgs(1))


def test_google_terminal_job_is_fetched_once():
    """batches.get carries all inlined responses — a terminal job is
    reused instead of re-downloaded by results()."""
    caller = GoogleGenAICaller(DEFAULT_GEMINI_MODEL)
    caller.Client = MagicMock()
    caller.Client.batches.create.return_value = SimpleNamespace(
        name="batches/123"
    )
    batch = caller.create_batch(_msgs(1))

    from google.genai import types as _t

    job = SimpleNamespace(
        state=_t.JobState.JOB_STATE_SUCCEEDED,
        dest=SimpleNamespace(
            inlined_responses=[
                SimpleNamespace(
                    metadata={"key": "req-0"},
                    response=_google_response("hi"),
                )
            ]
        ),
    )
    caller.Client.batches.get.return_value = job

    assert batch.status() is LLMBatchStatus.COMPLETED
    results = batch.results()
    results2 = batch.results()
    assert caller.Client.batches.get.call_count == 1
    assert results[0].Message.Message == "hi"
    assert results2[0].Message.Message == "hi"

    # a non-terminal job is NOT cached: status() polls afresh
    batch2 = caller.get_batch("batches/456", _msgs(1))
    caller.Client.batches.get.side_effect = [
        SimpleNamespace(state=_t.JobState.JOB_STATE_PENDING),
        SimpleNamespace(state=_t.JobState.JOB_STATE_SUCCEEDED, dest=None),
    ]
    assert batch2.status() is LLMBatchStatus.PENDING
    assert batch2.status() is LLMBatchStatus.COMPLETED
    assert caller.Client.batches.get.call_count == 3
