from types import GeneratorType
from typing import Any, ClassVar, List, Optional

from google import genai
from pydantic import ConfigDict, BaseModel
from openai.types.chat.chat_completion import ChoiceLogprobs
from openai.types.chat.chat_completion_token_logprob import (
    TopLogprob,
    ChatCompletionTokenLogprob,
)

from .batch import GoogleGenAIBatch
from ..batch import (
    _acreate_batch_safe,
    _create_batch_safe,
    _require_batch_max_tokens,
)
from ..constants import (
    LLM_BATCH_GEMINI_MAX_INLINE_BYTES,
    LLM_DEFAULT_MAX_TOKENS,
)
from ..llmtypes import (
    LLMCallArgNames,
    LLMCaller,
    LLMBatchRequest,
    BatchSupport,
    LLMMessage,
    LLMModelType,
    LLMToolCall,
)
from ..tooluse import Tool
from ..errors import (
    EmptyLLMResponse,
    InvalidProviderResponse,
    LLMContentFiltered,
    empty_response_error,
    ensure_nonempty,
    safe_usage,
)

# Part fields checked, in order, to name a part's type in error metadata
# see https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/inference#parts
_PART_FIELDS = (
    "function_call",
    "function_response",
    "text",
    "inline_data",
    "file_data",
    "executable_code",
    "code_execution_result",
)


def _part_type(part) -> str:
    if getattr(part, "thought", None):
        return "thought"
    for field in _PART_FIELDS:
        if getattr(part, field, None) is not None:
            return field
    return "unknown"


class GoogleGenAICaller(LLMCaller):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    Client: genai.client.Client

    Supports_Batch: ClassVar[bool] = True

    def __init__(self, model: str):
        Modtype = LLMModelType.get_type(model)
        model: LLMModelType = Modtype(Name=model)

        # Gemini Models
        client = genai.Client(**model.Client_Args)
        # TODO: support vertex models
        # client = genai.Client(
        #     vertexai=True, project="your-project-id", location="us-central1"
        # )

        call_arg_names = LLMCallArgNames(
            Model="model",
            Messages="contents",
            Max_Tokens=model.Max_Token_Arg_Name,
            Response_Schema="response_schema",
        )

        # drop CallArgs for google?
        super().__init__(
            Model=model,
            Func=client.models.generate_content,
            AFunc=client.aio.models.generate_content,
            Arg_Names=call_arg_names,
            Defaults={},
            Token_Window=model.Token_Window,
            Token_Limit_Completion=model.Token_Limit_Completion,
            Client=client,
        )

    def format_message(self, message: LLMMessage):
        ### Handle tool results
        if message.Role == "tool":
            return {
                "role": "tool",
                "parts": [
                    {
                        "function_response": {
                            "id": tc.ID,
                            "name": tc.Name,
                            "response": {"result": tc.Response},
                        },
                    }
                    for tc in message.ToolCalls
                ],
            }

        ### Handle assistant tool calls messages
        elif message.Role == "assistant" and message.ToolCalls is not None:
            return {
                "role": "model",
                "parts": [
                    {
                        "function_call": {
                            "id": tc.ID,
                            "name": tc.Name,
                            "args": tc.Args,
                        }
                    }
                    for tc in message.ToolCalls
                ],
            }
        ### Handle user messages which contain documents and/or images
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
                            "inline_data": {
                                "data": doc.encode(),
                                "mime_type": "application/pdf",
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
                    content.append(
                        {
                            "inline_data": {
                                "data": im.get_bytes(),
                                "mime_type": "image/png",
                            },
                        }
                    )

            # Add text
            if message.Message:
                content.append({"text": message.Message})

            return {"role": message.Role, "parts": content}
        else:
            role = message.Role
            if role == "assistant":
                role = "model"
            return {"role": role, "parts": [{"text": message.Message}]}

    def format_messagelist(self, messagelist: List[LLMMessage]):
        out = []
        sysmsgs = []
        for message in messagelist:
            if message.Role == "system":
                sysmsgs.append(message.Message)
            else:
                outmsg = self.format_message(message)
                if isinstance(outmsg, list):
                    out.extend(outmsg)
                else:
                    out.append(outmsg)
        if sysmsgs:
            self.Defaults["system"] = sysmsgs[0]
        else:
            self.Defaults.pop("system", None)
        return out

    def format_tool(self, tool: Tool):
        tool_dict = {
            "name": tool.name,
            "description": tool.description,
        }
        if tool.params:
            tool_dict["parameters"] = {
                "type": "OBJECT",
                "properties": {
                    key: val.dict(type_upper=True) for key, val in tool.params.items()
                },
                "required": [key for key, val in tool.params.items() if val.required],
            }
        return {"function_declarations": [tool_dict]}

    def _proc_call_args(self, messages, max_tokens, response_schema, **kwargs):
        kwargs = super()._proc_call_args(
            messages, max_tokens, response_schema, **kwargs
        )
        # move parameters into config argument for genai client
        config = {"system_instruction": kwargs.pop("system", None)}
        if "logprobs" in kwargs:
            config["response_logprobs"] = kwargs.pop("logprobs")
        if "top_logprobs" in kwargs:
            config["logprobs"] = kwargs.pop("top_logprobs")
        for arg in [
            self.Arg_Names.Max_Tokens,
            "tools",
            "temperature",
            "top_p",
            "top_k",
            "stop_sequences",
            "seed",
            "response_mime_type",
            "response_schema",
            "thinking_config",
        ]:
            config[arg] = kwargs.pop(arg, None)
        if config.get("response_schema"):
            config["response_mime_type"] = "application/json"
        else:
            config.pop("response_schema", None)
        kwargs["config"] = config
        return kwargs

    def format_output(
        self,
        output: Any,
        response_schema: Optional[type[BaseModel]] = None,
        latency: Optional[float] = None,
    ):
        if isinstance(output, GeneratorType):
            return output
        else:
            # get the model used for response
            response_model = self._parse_model_name_string(getattr(output, "model_version", None))
            ## token counts
            usage_metadata = getattr(output, "usage_metadata", None)
            if usage_metadata is not None:
                token_count_kwargs = {
                    "TokensUsed": usage_metadata.total_token_count,
                    "TokensUsedCompletion": usage_metadata.candidates_token_count,
                    "TokensUsedReasoning": usage_metadata.thoughts_token_count,
                }
            else:
                token_count_kwargs = {}
            #####
            error_meta = dict(
                provider="google",
                model=self.Model.Name,
                response_id=getattr(output, "response_id", None),
                usage=safe_usage(
                    usage_metadata,
                    "prompt_token_count",
                    "candidates_token_count",
                    "thoughts_token_count",
                    "total_token_count",
                ),
            )
            candidates = getattr(output, "candidates", None)
            if not candidates:
                block_reason = getattr(
                    getattr(output, "prompt_feedback", None), "block_reason", None
                )
                error_cls = LLMContentFiltered if block_reason else EmptyLLMResponse
                raise error_cls(
                    "Empty response: no candidates",
                    details={"block_reason": block_reason},
                    **error_meta,
                )
            candidate = candidates[0]
            error_meta["stop_reason"] = getattr(candidate, "finish_reason", None)
            parts = getattr(getattr(candidate, "content", None), "parts", None)
            error_meta["block_types"] = [_part_type(p) for p in parts or []]
            if not parts:
                raise empty_response_error("Empty response: no content parts", **error_meta)
            logprobs_result = getattr(candidate, "logprobs_result", None)
            if logprobs_result is not None:
                logprobs = ChoiceLogprobs(
                    content=[
                        ChatCompletionTokenLogprob(
                            token=chosen.token,
                            logprob=chosen.log_probability,
                            top_logprobs=[
                                TopLogprob(
                                    token=lpr_.token, logprob=lpr_.log_probability
                                )
                                for lpr_ in lpr.candidates
                            ],
                        )
                        for chosen, lpr in zip(
                            logprobs_result.chosen_candidates,
                            logprobs_result.top_candidates,
                        )
                    ]
                )
            else:
                logprobs = None
            text = getattr(parts[0], "text", None)
            if text:
                out = LLMMessage(
                    Role="assistant",
                    Message=text,
                    LogProbs=logprobs,
                    Latency=latency,
                    ResponseModel=response_model,
                    **token_count_kwargs,
                )
                return ensure_nonempty(out, **error_meta)
            elif getattr(parts[0], "function_call", None) is not None:
                tcs = [
                    LLMToolCall(
                        ID=p.function_call.id,
                        Name=p.function_call.name,
                        Args=p.function_call.args,
                    )
                    for p in parts
                    if getattr(p, "function_call", None) is not None
                ]
                out = LLMMessage(
                    Role="assistant",
                    ToolCalls=tcs,
                    LogProbs=logprobs,
                    Latency=latency,
                    ResponseModel=response_model,
                    **token_count_kwargs,
                )
                return ensure_nonempty(out, **error_meta)
            elif text is not None:
                raise empty_response_error(
                    "Empty response: no text or tool calls", **error_meta
                )
            else:
                raise InvalidProviderResponse(
                    "Output must be either content or tool call", **error_meta
                )

    # this is counting tokens with an API call
    # could count tokens locally with vertex sdk
    # https://medium.com/google-cloud/counting-gemini-text-tokens-locally-with-the-vertex-ai-sdk-78979fea6244
    def count_tokens(self, messagelist: List[LLMMessage]):
        return self.Client.models.count_tokens(
            model=self.Model.Api_Model_Name,
            contents=self.format_messagelist(messagelist),
        ).total_tokens

    def _batch_inlined_request(
        self, messages, custom_id, max_tokens, response_schema, call_kwargs
    ) -> genai.types.InlinedRequest:
        kwargs = self._proc_call_args(
            messages, max_tokens, response_schema, **call_kwargs
        )
        return genai.types.InlinedRequest(
            model=kwargs.pop("model", self.Model.Api_Model_Name),
            contents=kwargs["contents"],
            config=kwargs.get("config"),
            metadata={"key": custom_id} if custom_id else None,
        )

    def create_batch(
        self,
        requests,
        max_tokens=LLM_DEFAULT_MAX_TOKENS,
        response_schema=None,
        display_name: str | None = None,
        tag: str | None = None,
        **kwargs,
    ) -> GoogleGenAIBatch:
        _require_batch_max_tokens(max_tokens)
        reqs = self._coerce_batch_requests(requests)
        src = self._batch_src(reqs, max_tokens, response_schema, kwargs)
        create_kwargs = {}
        display_name = display_name or tag
        if display_name is not None:
            create_kwargs["config"] = genai.types.CreateBatchJobConfig(
                display_name=display_name
            )
        job = _create_batch_safe(
            lambda: self.Client.batches.create(
                model=self.Model.Api_Model_Name, src=src, **create_kwargs
            ),
            lambda: self._batch_by_tag(display_name),
            display_name,
        )
        return self.get_batch(job.name, reqs, response_schema)

    async def acreate_batch(
        self,
        requests,
        max_tokens=LLM_DEFAULT_MAX_TOKENS,
        response_schema=None,
        display_name: str | None = None,
        tag: str | None = None,
        **kwargs,
    ) -> GoogleGenAIBatch:
        _require_batch_max_tokens(max_tokens)
        reqs = self._coerce_batch_requests(requests)
        src = self._batch_src(reqs, max_tokens, response_schema, kwargs)
        create_kwargs = {}
        display_name = display_name or tag
        if display_name is not None:
            create_kwargs["config"] = genai.types.CreateBatchJobConfig(
                display_name=display_name
            )
        job = await _acreate_batch_safe(
            lambda: self.Client.aio.batches.create(
                model=self.Model.Api_Model_Name, src=src, **create_kwargs
            ),
            lambda: self._abatch_by_tag(display_name),
            display_name,
        )
        return self.get_batch(job.name, reqs, response_schema)

    def _batch_src(self, reqs, max_tokens, response_schema, kwargs):
        """Build the inlined request list, refusing payloads over the
        ~20 MB inline limit (there is no file-based batch input here)."""
        src = [
            self._batch_inlined_request(
                req.Messages, req.Custom_Id, max_tokens, response_schema, kwargs
            )
            for req in reqs
        ]
        size = sum(len(r.model_dump_json()) for r in src)
        if size > LLM_BATCH_GEMINI_MAX_INLINE_BYTES:
            raise ValueError(
                f"Gemini inlined batch payloads must stay under ~"
                f"{LLM_BATCH_GEMINI_MAX_INLINE_BYTES // (1024 * 1024)} MB, "
                f"got {size} bytes over {len(src)} requests"
            )
        return src

    def get_batch(
        self, batch_id: str, requests, response_schema=None
    ) -> GoogleGenAIBatch:
        return GoogleGenAIBatch(
            self, batch_id, self._coerce_batch_requests(requests), response_schema
        )

    def _batch_by_tag(self, tag: str):
        """A job whose display_name matches ``tag``, or ``None``."""
        for job in self.Client.batches.list():
            if getattr(job, "display_name", None) == tag:
                return job
        return None

    async def _abatch_by_tag(self, tag: str):
        async for job in self.Client.aio.batches.list():
            if getattr(job, "display_name", None) == tag:
                return job
        return None

    def _probe_batch_support(self) -> BatchSupport:
        # iterating fetches the first page; next_page() raises IndexError
        # on an empty result
        next(iter(self.Client.batches.list()), None)
        return BatchSupport.SUPPORTED

    async def _aprobe_batch_support(self) -> BatchSupport:
        pager = self.Client.aio.batches.list()
        try:
            await pager.__anext__()
        except StopAsyncIteration:
            pass
        return BatchSupport.SUPPORTED
