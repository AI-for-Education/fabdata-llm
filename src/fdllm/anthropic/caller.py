import os
from typing import ClassVar, List, Optional
from types import GeneratorType
import json
import time

import anthropic
from anthropic import Anthropic, AsyncAnthropic
from anthropic.types.beta import BetaThinkingBlock, BetaToolUseBlock, BetaTextBlock
from pydantic import BaseModel, ConfigDict

from .batch import AnthropicBatch
from ..batch import _require_batch_max_tokens
from ..constants import (
    LLM_BATCH_ANTHROPIC_MAX_BYTES,
    LLM_BATCH_ANTHROPIC_MAX_REQUESTS,
    LLM_DEFAULT_MAX_TOKENS,
)
from ..llmtypes import (
    LLMCaller,
    LLMCallArgNames,
    AnthropicModelType,
    AnthropicStreamingModelType,
    LLMModelType,
    LLMBatchRequest,
    BatchSupport,
    LLMMessage,
    LLMToolCall,
    LLMDocument,
)
from ..tooluse import Tool
from ..errors import empty_response_error, ensure_nonempty, safe_usage
from ..decorators import delayedretry


# request-option kwargs the SDK accepts on create() but which are not valid
# message params for a batch request
_BATCH_PARAM_STRIP_KEYS = frozenset(
    {"extra_headers", "extra_query", "extra_body", "timeout"}
)


def _thinking_tokens(usage) -> int:
    """Billed thinking tokens from usage.output_tokens_details.

    Older SDKs don't declare the field, so it arrives as a pydantic extra
    (a plain dict); newer SDKs may expose it as a typed object.
    """
    details = getattr(usage, "output_tokens_details", None)
    if details is None:
        return 0
    if isinstance(details, dict):
        return details.get("thinking_tokens") or 0
    return getattr(details, "thinking_tokens", 0) or 0


class ClaudeCaller(LLMCaller):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    Client: anthropic._base_client.BaseClient
    AClient: anthropic._base_client.BaseClient

    Supports_Batch: ClassVar[bool] = True

    def __init__(self, model: str):
        Modtype = LLMModelType.get_type(model)
        if Modtype not in [AnthropicModelType, AnthropicStreamingModelType]:
            raise ValueError(f"{model} is not supported")

        model_: LLMModelType = Modtype(Name=model)
        # fdllm's retry loop is the only retry layer (see fdllm.retry); an
        # explicit max_retries in Client_Args still wins
        client_args = {"max_retries": 0, **model_.Client_Args}
        client = Anthropic(**client_args)
        aclient = AsyncAnthropic(**client_args)

        call_arg_names = LLMCallArgNames(
            Model="model",
            Messages="messages",
            Max_Tokens=model_.Max_Token_Arg_Name,
            Response_Schema="tools",
        )

        super().__init__(
            Model=model_,
            Func=client.beta.messages.create,
            AFunc=aclient.beta.messages.create,
            Arg_Names=call_arg_names,
            Token_Window=model_.Token_Window,
            Token_Limit_Completion=model_.Token_Limit_Completion,
            Client=client,
            AClient=aclient,
        )

    def format_message(self, message: LLMMessage):
        if message.Role == "tool":
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tc.ID,
                        "content": tc.Response,
                    }
                    for tc in message.ToolCalls
                ],
            }
        elif message.Role == "assistant" and message.ToolCalls is not None:
            out = {"role": "assistant", "content": []}
            if message.Message:
                out["content"].append({"type": "text", "text": message.Message})
            for tc in message.ToolCalls:
                out["content"].append(
                    {
                        "type": "tool_use",
                        "id": tc.ID,
                        "name": tc.Name,
                        "input": tc.Args,
                    }
                )
            return out
        elif message.Role == "user" and (
            message.Documents is not None or message.Images is not None
        ):
            content = []

            # Add documents
            if message.Documents is not None:
                if not self.Model.Document:
                    raise NotImplementedError(
                        f"Tried to pass documents but {self.Model.Name} doesn't support documents"
                    )
                for doc in message.Documents:
                    content.append(
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": doc.encode(),
                            },
                        }
                    )

            # Add images
            if message.Images is not None:
                if not self.Model.Vision:
                    raise NotImplementedError(
                        f"Tried to pass images but {self.Model.Name} doesn't support images"
                    )
                for im in message.Images:
                    if im.Url and (im.Img is None):
                        raise NotImplementedError(
                            "Anthropic API does not support images by URL"
                        )
                    content.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": im.encode(),
                            },
                        }
                    )

            # Add text
            if message.Message:
                content.append({"type": "text", "text": message.Message})

            return {"role": message.Role, "content": content}
        else:
            return {"role": message.Role, "content": message.Message}

    def format_messagelist(self, messagelist: List[LLMMessage]):
        out = []
        sysmsgs = []
        for message in messagelist:
            if message.Role == "system":
                sysmsgs.append(message.Message)
            else:
                out.append(self.format_message(message))
        if sysmsgs:
            self.Defaults["system"] = sysmsgs[0]
        else:
            self.Defaults.pop("system", None)
        return out

    def format_output(
        self,
        output,
        response_schema: Optional[type[BaseModel]] = None,
        latency: Optional[float] = None,
    ):
        if isinstance(output, GeneratorType):
            return output
        else:
            # get the model used for response
            response_model = self._parse_model_name_string(getattr(output, "model", None))
            content = getattr(output, "content", None)
            error_meta = dict(
                provider="anthropic",
                model=self.Model.Name,
                response_id=getattr(output, "id", None),
                stop_reason=getattr(output, "stop_reason", None),
                block_types=[getattr(b, "type", type(b).__name__) for b in content or []],
                usage=safe_usage(
                    getattr(output, "usage", None), "input_tokens", "output_tokens"
                ),
            )
            if not content:
                raise empty_response_error("Empty response: no content blocks", **error_meta)
            if isinstance(content[0], BetaThinkingBlock):
                content.pop(0)
                if not content:
                    raise empty_response_error(
                        "Empty response: only a thinking block was returned",
                        **error_meta,
                    )
            #### token counts
            usage = getattr(output, "usage", None)
            if usage is not None:
                total_tokens = usage.input_tokens + usage.output_tokens
                completion_tokens = usage.output_tokens
                reasoning_tokens = _thinking_tokens(usage)
            else:
                total_tokens = None
                completion_tokens = None
                reasoning_tokens = None
            token_count_kwargs = dict(
                TokensUsed=total_tokens,
                TokensUsedCompletion=completion_tokens,
                TokensUsedReasoning=reasoning_tokens,
            )
            if isinstance(content[0], BetaToolUseBlock):
                if response_schema is not None:
                    ### if the user has set a response_schema then the tool use block is
                    ### to be processed as an output format, not as a tool call
                    structured_json = output.content[0].input
                    formatted_content = json.dumps(structured_json)
                    out = LLMMessage(
                        Role="assistant",
                        Message=formatted_content,
                        Latency=latency,
                        ResponseModel=response_model,
                        **token_count_kwargs,
                    )
                else:
                    # otherwise it should be processed as a tool call
                    out = LLMMessage(
                        Role="assistant",
                        Message="",
                        Latency=latency,
                        ResponseModel=response_model,
                        **token_count_kwargs,
                    )
                    # Process ALL content items as tool calls
                    # Anthropic documents tool-first responses such as
                    # thinking -> tool_use and multiple tool_use blocks.
                    # If they later expand this branch to allow trailing
                    # non-tool blocks after a tool-first start, revisit
                    # this loop and add coverage for that ordering.
                    out.ToolCalls = []
                    for tcout in content:
                        tc = LLMToolCall(
                            ID=tcout.id,
                            Name=tcout.name,
                            Args=tcout.input,
                        )
                        out.ToolCalls.append(tc)
                    return ensure_nonempty(out, **error_meta)
            else:
                text = "".join(
                    b.text for b in content if isinstance(b, BetaTextBlock)
                ).strip()
                out = LLMMessage(
                    Role="assistant",
                    Message=text,
                    Latency=latency,
                    ResponseModel=response_model,
                    **token_count_kwargs,
                )
            if len(content) > 1:
                tool_blocks = [
                    b for b in content[1:] if isinstance(b, BetaToolUseBlock)
                ]
                if tool_blocks:
                    out.ToolCalls = []
                    for tcout in tool_blocks:
                        tc = LLMToolCall(
                            ID=tcout.id,
                            Name=tcout.name,
                            Args=tcout.input,
                        )
                        out.ToolCalls.append(tc)
            return ensure_nonempty(out, **error_meta)

    def format_tool(self, tool: Tool):
        return {
            "name": tool.name,
            "description": tool.description,
            "input_schema": {
                "type": "object",
                "properties": {key: val.dict() for key, val in tool.params.items()},
                "required": [key for key, val in tool.params.items() if val.required],
            },
        }

    def _proc_call_args(self, messages, max_tokens, response_schema, **kwargs):
        def resolve_refs(indict, refdict={}):
            outdict = indict.copy()
            for key, val in indict.items():
                if isinstance(key, str) and key == "$ref":
                    if len(indict) > 1:
                        raise
                    if isinstance(val, str) and val in refdict:
                        return refdict[val]
                elif isinstance(key, str) and key == "$defs":
                    for refname, refval in val.items():
                        refdict[f"#/$defs/{refname}"] = refval
                elif isinstance(val, dict):
                    outdict[key] = resolve_refs(val, refdict)
                else:
                    outdict[key] = val
            return outdict

        if response_schema is not None:
            response_schema_resolved = resolve_refs(
                response_schema.model_json_schema(), {}
            )
            response_schema = [
                {
                    "name": response_schema_resolved["title"],
                    "input_schema": {
                        "type": "object",
                        "properties": response_schema_resolved["properties"],
                    },
                }
            ]
            kwargs["tool_choice"] = {
                "type": "tool",
                "name": response_schema_resolved["title"],
            }
        kwargs = super()._proc_call_args(
            messages, max_tokens, response_schema, **kwargs
        )
        return kwargs

    # def tokenize(self, messagelist: List[LLMMessage]):
    #     return tokenizer(self.format_messagelist(messagelist))

    def count_tokens(self, messagelist: List[LLMMessage]):
        return self.Client.beta.messages.count_tokens(
            model=self.Model.Api_Model_Name,
            messages=self.format_messagelist(messagelist),
        ).input_tokens

    def _batch_request_params(
        self, messages, max_tokens, response_schema, call_kwargs
    ) -> tuple[dict, list]:
        kwargs = self._proc_call_args(
            messages, max_tokens, response_schema, **call_kwargs
        )
        # "betas" is a create-level argument, not a message param
        betas = kwargs.pop("betas", None) or []
        params = {
            key: val
            for key, val in kwargs.items()
            if key not in _BATCH_PARAM_STRIP_KEYS
        }
        return params, betas

    def _batch_create_kwargs(
        self, requests, max_tokens, response_schema, tag, kwargs
    ):
        if len(requests) > LLM_BATCH_ANTHROPIC_MAX_REQUESTS:
            raise ValueError(
                f"Anthropic batches accept at most "
                f"{LLM_BATCH_ANTHROPIC_MAX_REQUESTS} requests, "
                f"got {len(requests)}"
            )
        # merge "betas" (from kwargs or Model.Call_Args) into the
        # create-level betas argument; remaining kwargs are call args
        betas = list(kwargs.pop("betas", None) or [])
        batch_requests = []
        size = 0
        for req in requests:
            params, req_betas = self._batch_request_params(
                req.Messages, max_tokens, response_schema, kwargs
            )
            if tag is not None:
                # the batch API has no create-level metadata; the only
                # label channel is per-request metadata.user_id
                metadata = dict(params.get("metadata") or {})
                metadata.setdefault("user_id", tag)
                params["metadata"] = metadata
            for beta in req_betas:
                if beta not in betas:
                    betas.append(beta)
            entry = {"custom_id": req.Custom_Id, "params": params}
            size += len(json.dumps(entry))
            batch_requests.append(entry)
        if size > LLM_BATCH_ANTHROPIC_MAX_BYTES:
            raise ValueError(
                f"Anthropic batch payload exceeds "
                f"{LLM_BATCH_ANTHROPIC_MAX_BYTES // (1024 * 1024)} MB "
                f"({size} bytes)"
            )
        out = {"requests": batch_requests}
        if betas:
            out["betas"] = betas
        return out

    def create_batch(
        self,
        requests,
        max_tokens=LLM_DEFAULT_MAX_TOKENS,
        response_schema=None,
        tag: str | None = None,
        **kwargs,
    ) -> AnthropicBatch:
        _require_batch_max_tokens(max_tokens)
        reqs = self._coerce_batch_requests(requests)
        batch = self.Client.beta.messages.batches.create(
            **self._batch_create_kwargs(
                reqs, max_tokens, response_schema, tag, kwargs
            )
        )
        return self.get_batch(batch.id, reqs, response_schema)

    async def acreate_batch(
        self,
        requests,
        max_tokens=LLM_DEFAULT_MAX_TOKENS,
        response_schema=None,
        tag: str | None = None,
        **kwargs,
    ) -> AnthropicBatch:
        _require_batch_max_tokens(max_tokens)
        reqs = self._coerce_batch_requests(requests)
        batch = await self.AClient.beta.messages.batches.create(
            **self._batch_create_kwargs(
                reqs, max_tokens, response_schema, tag, kwargs
            )
        )
        return self.get_batch(batch.id, reqs, response_schema)

    def get_batch(
        self, batch_id: str, requests, response_schema=None
    ) -> AnthropicBatch:
        return AnthropicBatch(
            self, batch_id, self._coerce_batch_requests(requests), response_schema
        )

    def _probe_batch_support(self) -> BatchSupport:
        self.Client.beta.messages.batches.list(limit=1)
        return BatchSupport.SUPPORTED

    async def _aprobe_batch_support(self) -> BatchSupport:
        await self.AClient.beta.messages.batches.list(limit=1)
        return BatchSupport.SUPPORTED


class ClaudeStreamingCaller(ClaudeCaller):
    # Retries follow the shared rules in fdllm.retry. Re-sending is safe: _call
    # reads the whole stream before anything is returned, so a failed attempt
    # (connection reset, an error event mid-stream) leaves nothing behind.

    def __init__(self, model: str):
        super().__init__(model)

        self.Func = self.Client.beta.messages.stream
        self.AFunc = self.AClient.beta.messages.stream

    def _call(self, *args, **kwargs):
        """Single streaming API call, returning (final message, latency)."""
        start_time = time.perf_counter()
        with self.Func(*args, **kwargs) as stream:
            # the SDK's accumulator drops output_tokens_details from
            # message_delta, so capture it from the raw events
            details = None
            for event in stream:
                if event.type == "message_delta":
                    details = getattr(event.usage, "output_tokens_details", None)
            out = stream.get_final_message()
        latency = time.perf_counter() - start_time
        if details is not None and _thinking_tokens(out.usage) == 0:
            out.usage.output_tokens_details = details
        return out, latency

    async def _acall(self, *args, **kwargs):
        """Single async streaming API call, returning (final message, latency)."""
        start_time = time.perf_counter()
        async with self.AFunc(*args, **kwargs) as stream:
            details = None
            async for event in stream:
                if event.type == "message_delta":
                    details = getattr(event.usage, "output_tokens_details", None)
            out = await stream.get_final_message()
        latency = time.perf_counter() - start_time
        if details is not None and _thinking_tokens(out.usage) == 0:
            out.usage.output_tokens_details = details
        return out, latency


# def tokenizer(messagelist):
#     tokenizer_ = get_tokenizer()
#     outstrs = [f"role: {msg['role']} content: {msg['content']}" for msg in messagelist]
#     return tokenizer_.encode("\n".join(outstrs))
