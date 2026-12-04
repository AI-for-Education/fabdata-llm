from __future__ import annotations

import base64
import datetime
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from copy import copy
from enum import Enum
from io import BytesIO
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
)

if TYPE_CHECKING:
    from .batch import LLMBatch

import numpy as np
from PIL import Image, ImageFile
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.dataclasses import dataclass

# Tenacity imports for superior retry functionality
from tenacity import (
    AsyncRetrying,
    Retrying,
    after_log,
    before_log,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from .constants import (
    LLM_DEFAULT_MAX_RETRIES,
    LLM_DEFAULT_MAX_TOKENS,
)
from .errors import LLMResponseModelNameMismatch, classify_probe_error
from .logging_utils import get_logger, log_call_completion, log_call_start
from .retry import record_attempts, should_retry, wait_retry_after
from .sysutils import deepmerge_dicts, get_google_token, load_models


class LLMModelType(BaseModel):
    Name: str | None  # why is name optional?
    Api_Interface: str
    Api_Key_Env_Var: str | None = None
    Api_Model_Name: str | None = None
    Max_Token_Arg_Name: str = "max_completion_tokens"
    Token_Window: int
    Token_Limit_Completion: int | None = None
    Client_Args: dict = Field(default_factory=dict)
    Call_Args: dict = Field(default_factory=dict)
    Extra_Body: dict = Field(default_factory=dict)
    Tool_Use: bool = False
    Vision: bool = False
    Document: bool = False
    Flexible_SysMsg: bool = True
    _default_client_args = {}

    def __init__(self, Name):
        models = load_models()
        if Name not in models:
            raise NotImplementedError(
                f"{Name} is not a recognised model name, check models.yaml"
            )

        # initialize pydantic object with the config
        model_config = copy(models[Name])
        super().__init__(Name=Name, **model_config)

        # if no Api_Model_Name is set we use the model name directly
        if self.Api_Model_Name is None:
            self.Api_Model_Name = Name
        # apply defaults from subclass
        self.Client_Args = deepmerge_dicts(
            self._default_client_args, model_config.get("Client_Args", {})
        )
        self._set_api_key_from_env()

    @property
    def Slug(self) -> str:
        """Filename-safe version of ``Name`` (e.g. for ``batch.save()`` files)."""
        return re.sub(r"[^A-Za-z0-9._-]+", "_", self.Name or "")

    @classmethod
    def model_types(cls) -> dict[str, type[LLMModelType]]:
        return {
            "OpenAI": OpenAIModelType,
            "OpenAICompletions": OpenAICompletionsModelType,
            "AzureOpenAI": AzureOpenAIModelType,
            "AzureMistralAI": AzureMistralAIModelType,
            "Anthropic": AnthropicModelType,
            "AnthropicStreaming": AnthropicStreamingModelType,
            "VertexAI": VertexAIModelType,
            "GoogleGenAI": GoogeGenAIModelType,
            "Bedrock": BedrockModelType,
        }

    @classmethod
    def get_type(cls, name) -> type[LLMModelType]:
        models = load_models()
        if name not in models:
            raise NotImplementedError(
                f"{name} is not a recognised model name, check models.yaml"
            )
        MODEL_TYPES = cls.model_types()
        if models[name]["Api_Interface"] not in MODEL_TYPES:
            raise ValueError(
                f"Unknown api_interface setting {models[name]['Api_Interface']}, check models.yaml config file"
            )
        else:
            return MODEL_TYPES[models[name]["Api_Interface"]]

    def _set_api_key_from_env(self):
        if self.Client_Args.get("api_key", None) is None:
            if (self.Api_Key_Env_Var is None) or (
                self.Api_Key_Env_Var not in os.environ
            ):
                raise ValueError(
                    f"{self.Name} does not have api_key or Api_Key_Env_Var set"
                )
            self.Client_Args["api_key"] = os.environ[self.Api_Key_Env_Var]


class OpenAIModelType(LLMModelType):
    Api_Key_Env_Var: str = "OPENAI_API_KEY"


class OpenAICompletionsModelType(LLMModelType):
    Api_Key_Env_Var: str = "OPENAI_API_KEY"
    Max_Token_Arg_Name: str = "max_tokens"


class AzureOpenAIModelType(LLMModelType):
    Api_Key_Env_Var: str = "AZURE_OPENAI_API_KEY"


class AzureMistralAIModelType(LLMModelType):
    Api_Key_Env_Var: str = "MISTRAL_API_KEY"


class AnthropicModelType(LLMModelType):
    Api_Key_Env_Var: str = "ANTHROPIC_API_KEY"


class AnthropicStreamingModelType(LLMModelType):
    Api_Key_Env_Var: str = "ANTHROPIC_API_KEY"


class BedrockModelType(LLMModelType):
    Api_Key_Env_Var: str = "AWS_API_KEYS"

    def _set_api_key_from_env(self):
        if "aws_access_key_id" not in self.Client_Args:
            env_api_key = os.getenv(self.Api_Key_Env_Var)
            aws_access_key_id, aws_secret_access_key = env_api_key.split(" ")
            self.Client_Args["aws_access_key_id"] = aws_access_key_id
            self.Client_Args["aws_secret_access_key"] = aws_secret_access_key


class VertexAIModelType(LLMModelType):

    def _set_api_key_from_env(self):
        if "api_key" not in self.Client_Args:
            self.Client_Args["api_key"] = get_google_token()


class GoogeGenAIModelType(LLMModelType):
    Api_Key_Env_Var: str = "GEMINI_API_KEY"


class LLMMessage(BaseModel):
    Role: Literal["user", "assistant", "system", "tool", "error"]
    Message: str | None = None
    Images: list[LLMImage] | None = None
    Documents: list[LLMDocument] | None = None
    ToolCalls: list[LLMToolCall] | None = None
    TokensUsed: int | None = None
    TokensUsedCompletion: int | None = None
    TokensUsedReasoning: int | None = None
    LogProbs: Any | None = None
    Latency: float | None = None
    ResponseModel: str | None = None
    DateUTC: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)

    @field_validator("ToolCalls")
    @classmethod
    def _empty_tool_calls_to_none(cls, v):
        # chat.py reads ToolCalls[0] whenever ToolCalls is not None
        return v or None

    def __eq__(self, __value: object) -> bool:
        # exclude timestamp from equality test
        if isinstance(__value, self.__class__):
            return (
                self.Role == __value.Role
                and self.Message == __value.Message
                and self.Images == __value.Images
                and self.TokensUsed == __value.TokensUsed
            )
        else:
            return super().__eq__(__value)

    model_config = {"arbitrary_types_allowed": True}


class LLMToolCall(BaseModel):
    ID: str | None
    Name: str
    Args: dict = Field(default_factory=dict)
    Response: str | None = None


class LLMImage(BaseModel):
    Url: str | None = None
    Img: Image.Image | Path | None = None
    Detail: Literal["low", "high"] = "low"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._format_image()

    @classmethod
    def list_from_images(
        cls, images: list[Image.Image] | None, detail: Literal["low", "high"] = "low"
    ):
        if images is None:
            return
        else:
            return [cls(Img=img, Detail=detail) for img in images]

    def encode(self):
        if self.Img is None:
            return
        img_byte_arr = self.get_bytes()
        return base64.b64encode(img_byte_arr).decode("utf-8")

    def get_bytes(self):
        if self.Img is None:
            return
        img_byte_arr = BytesIO()
        self.Img.convert("RGB").save(img_byte_arr, format="png")
        return img_byte_arr.getvalue()

    def tokenize(self):
        if self.Detail == "low":
            return 85
        else:
            if self.Img is None:
                # if image is url we use worst case scenario
                # for width and height
                width, height = 2048, 768
            else:
                width, height = self.Img.size
            ngridw = int(np.ceil(width / 512))
            ngridh = int(np.ceil(height / 512))
            ntiles = ngridw * ngridh
            return ntiles * 170 + 85

    def _format_image(self):
        im = self.Img
        if im is None:
            return
        if isinstance(im, Path):
            im = Image.open(im)
        detail = self.Detail
        width, height = im.size
        if detail == "low":
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            im = im.resize((512, 512), Image.BILINEAR)
        else:
            maxdim = max(width, height)
            if maxdim > 2048:
                width = width * (2048 / maxdim)
                height = height * (2048 / maxdim)
            shortestdim = min(width, height)
            scale = min(768 / shortestdim, 1)
            finalwidth = int(width * scale)
            finalheight = int(height * scale)
            im = im.resize((finalwidth, finalheight), Image.BILINEAR)
        self.Img = im

    model_config = {"arbitrary_types_allowed": True}


class LLMDocument(BaseModel):
    Path_: Path | None = Field(None, alias="Path")
    Data: bytes | None = None
    Filename: str | None = None

    model_config = {"arbitrary_types_allowed": True, "populate_by_name": True}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._load_if_path()

    def _load_if_path(self):
        """Load PDF data from path if provided."""
        if self.Path_ is not None and self.Data is None:
            self.Data = self.Path_.read_bytes()
            if self.Filename is None:
                self.Filename = self.Path_.name

    def encode(self) -> str:
        """Return base64-encoded PDF data."""
        if self.Data is None:
            raise ValueError("No document data available")
        return base64.b64encode(self.Data).decode("utf-8")

    def get_filename(self) -> str:
        """Return filename, defaulting to 'document.pdf'."""
        return self.Filename or "document.pdf"

    @classmethod
    def list_from_paths(cls, paths: list[Path] | None) -> list[LLMDocument] | None:
        """Convenience method to create documents from a list of paths."""
        if paths is None:
            return None
        return [cls(Path=p) for p in paths]


class LLMBatchRequest(BaseModel):
    """One request in a provider batch job (see ``LLMCaller.create_batch``).

    ``Messages`` accepts a single LLMMessage or a message list, like
    ``LLMCaller.call``. ``Custom_Id`` is the provider-side request id and
    defaults to ``req-{index}``. Call settings are shared across the whole
    batch — pass them to ``create_batch`` like a normal ``call``.
    """

    Messages: list[LLMMessage]
    Custom_Id: str | None = None

    @field_validator("Messages", mode="before")
    @classmethod
    def _single_message_to_list(cls, v):
        return [v] if isinstance(v, LLMMessage) else v

    @field_validator("Custom_Id")
    @classmethod
    def _custom_id_format(cls, v):
        # Anthropic requires ^[a-zA-Z0-9_-]{1,64}$ and rejects the whole
        # batch at creation otherwise; the strictest rule the providers
        # share, enforced here so a bad id fails fast instead of at submit
        if v is not None and not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", v):
            raise ValueError(
                f"Custom_Id {v!r} is invalid: provider batch APIs require "
                "^[a-zA-Z0-9_-]{1,64}$"
            )
        return v

    model_config = {"arbitrary_types_allowed": True}


class LLMBatchResult(BaseModel):
    """Outcome of one request in a provider batch job, in submission order.

    Exactly one of ``Message``/``Error`` is set: ``Message`` for a formatted
    response, ``Error`` for a request the provider rejected or whose response
    could not be formatted.
    """

    Custom_Id: str
    Message: LLMMessage | None = None
    Error: BaseException | None = None

    model_config = {"arbitrary_types_allowed": True}


@dataclass(config=ConfigDict(validate_assignment=True))
class LLMCallArgNames:
    Messages: str
    Model: str
    Max_Tokens: str
    Response_Schema: str | None = None


class ResponseValidationMode(str, Enum):
    STRICT = "strict"
    ALLOW_PARTIAL = "allow_partial"
    ALLOW_ALL = "allow_all"


class BatchSupport(str, Enum):
    """Outcome of a live provider batch-endpoint probe.

    ``SUPPORTED``: the endpoint answered (any routed response, including
    auth failures). ``UNSUPPORTED``: the provider has no batch route.
    ``UNKNOWN``: the probe was inconclusive (network error, 5xx, ...).
    """

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class LLMCaller(ABC, BaseModel):
    Model: LLMModelType
    Func: Callable[..., Any]
    AFunc: Callable[..., Awaitable[Any]]
    Token_Window: int
    Token_Limit_Completion: int | None = None
    Defaults: dict = Field(default_factory=dict)
    Arg_Names: LLMCallArgNames | None = None
    response_model_validation_mode: ResponseValidationMode = (
        ResponseValidationMode.ALLOW_ALL
    )

    # subclasses that implement create_batch/acreate_batch set this True
    Supports_Batch: ClassVar[bool] = False

    @property
    def logger(self) -> logging.Logger:
        """Get logger instance for this caller."""
        return get_logger(f"caller.{self.Model.Name or 'unknown'}")

    def _retry_kwargs(self):
        """Tenacity settings for re-sending a request, shared by call and acall.

        Transient transport/HTTP errors and LLMResponseErrors flagged as
        retryable (e.g. a transient empty response) draw on the same attempt
        budget; see fdllm.retry.should_retry. The server's Retry-After is
        honoured, otherwise the wait backs off exponentially.
        """
        return dict(
            stop=stop_after_attempt(LLM_DEFAULT_MAX_RETRIES),
            wait=wait_retry_after(wait_exponential(multiplier=1, min=1, max=60)),
            retry=retry_if_exception(should_retry),
            before=before_log(self.logger, logging.DEBUG),
            before_sleep=before_sleep_log(self.logger, logging.WARNING, exc_info=True),
            after=after_log(self.logger, logging.DEBUG),
            reraise=True,
        )

    @abstractmethod
    def format_message(self, message: LLMMessage):
        pass

    @abstractmethod
    def format_messagelist(self, messagelist: list[LLMMessage]):
        pass

    @abstractmethod
    def format_output(
        self, output: Any, response_schema: type[BaseModel] | None = None
    ) -> LLMMessage:
        pass

    def tokenize(self, messagelist: list[LLMMessage]) -> list[int]:
        pass

    def count_tokens(self, messagelist: list[LLMMessage]) -> int:
        return len(self.tokenize(messagelist))

    def format_tool(self, tool):
        pass

    def format_tools(self, tools):
        return [self.format_tool(tool) for tool in tools]

    def sanitize_messagelist(
        self, messagelist: list[LLMMessage], min_new_token_window: int
    ) -> list[LLMMessage]:
        out = messagelist
        while self.Token_Window - self.count_tokens(messagelist) < min_new_token_window:
            out = out[1:]
        return out

    def call(
        self,
        messages: list[LLMMessage] | LLMMessage,
        max_tokens: int | None = LLM_DEFAULT_MAX_TOKENS,
        response_schema: type[BaseModel] | None = None,
        **kwargs,
    ):
        # Ensure messages is a list for logging
        msg_list = messages if isinstance(messages, list) else [messages]

        # Log call start
        start_time = log_call_start(self.logger, self.Model.Name, msg_list, "sync")

        attempts = 0
        try:
            kwargs = self._proc_call_args(
                messages, max_tokens, response_schema, **kwargs
            )
            for attempt in Retrying(**self._retry_kwargs()):
                with attempt:
                    attempts = attempt.retry_state.attempt_number
                    response, latency = self._call(**kwargs)
                    formatted_output = self.format_output(
                        response, response_schema=response_schema, latency=latency
                    )
                    self._validate_response_model(formatted_output)

            # Log successful completion
            log_call_completion(self.logger, self.Model.Name, start_time, response)
            return formatted_output
        except Exception as e:
            record_attempts(e, attempts)
            # Log failed completion
            log_call_completion(self.logger, self.Model.Name, start_time, error=e)
            raise

    async def acall(
        self,
        messages: list[LLMMessage] | LLMMessage,
        max_tokens: int | None = LLM_DEFAULT_MAX_TOKENS,
        response_schema: type[BaseModel] | None = None,
        **kwargs,
    ):
        # Ensure messages is a list for logging
        msg_list = messages if isinstance(messages, list) else [messages]

        # Log call start
        start_time = log_call_start(self.logger, self.Model.Name, msg_list, "async")

        attempts = 0
        try:
            kwargs = self._proc_call_args(
                messages, max_tokens, response_schema, **kwargs
            )
            async for attempt in AsyncRetrying(**self._retry_kwargs()):
                with attempt:
                    attempts = attempt.retry_state.attempt_number
                    response, latency = await self._acall(**kwargs)
                    formatted_output = self.format_output(
                        response, response_schema=response_schema, latency=latency
                    )
                    self._validate_response_model(formatted_output)

            # Log successful completion
            log_call_completion(self.logger, self.Model.Name, start_time, response)
            return formatted_output
        except Exception as e:
            record_attempts(e, attempts)
            # Log failed completion
            log_call_completion(self.logger, self.Model.Name, start_time, error=e)
            raise

    def create_batch(
        self,
        requests: list[LLMBatchRequest | list[LLMMessage] | LLMMessage],
        max_tokens: int | None = LLM_DEFAULT_MAX_TOKENS,
        response_schema: type[BaseModel] | None = None,
        **kwargs,
    ) -> "LLMBatch":
        """Submit a provider-side batch job and return its handle.

        ``max_tokens``, ``response_schema`` and any further call kwargs
        apply to every request in the batch, like ``call``. Provider
        batches are processed asynchronously (usually at a reduced price);
        poll with ``batch.status()`` then collect with ``batch.results()``,
        or block with ``batch.wait()``. See ``call_batch`` for the one-shot
        form.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support provider batch mode"
        )

    async def acreate_batch(
        self,
        requests: list[LLMBatchRequest | list[LLMMessage] | LLMMessage],
        max_tokens: int | None = LLM_DEFAULT_MAX_TOKENS,
        response_schema: type[BaseModel] | None = None,
        **kwargs,
    ) -> "LLMBatch":
        """Async ``create_batch``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support provider batch mode"
        )

    def check_batch_support(self) -> BatchSupport:
        """Probe the provider's batch endpoint to check batch support.

        For callers with no batch implementation this returns
        ``BatchSupport.UNSUPPORTED`` without any network call. Otherwise it
        sends one read-only list request: ``BatchSupport.SUPPORTED`` means
        the endpoint answered (an auth error still proves the route
        exists), ``BatchSupport.UNSUPPORTED`` means the provider has no
        batch route, and ``BatchSupport.UNKNOWN`` means the probe was
        inconclusive.
        """
        if not self.Supports_Batch:
            return BatchSupport.UNSUPPORTED
        try:
            return self._probe_batch_support()
        except Exception as e:
            return BatchSupport(classify_probe_error(e))

    async def acheck_batch_support(self) -> BatchSupport:
        """Async ``check_batch_support``."""
        if not self.Supports_Batch:
            return BatchSupport.UNSUPPORTED
        try:
            return await self._aprobe_batch_support()
        except Exception as e:
            return BatchSupport(classify_probe_error(e))

    def _probe_batch_support(self) -> BatchSupport:
        raise NotImplementedError

    async def _aprobe_batch_support(self) -> BatchSupport:
        raise NotImplementedError

    def get_batch(
        self,
        batch_id: str,
        requests: list[LLMBatchRequest | list[LLMMessage] | LLMMessage],
        response_schema: type[BaseModel] | None = None,
    ) -> "LLMBatch":
        """Re-attach to an already submitted provider batch job.

        Batch jobs can outlive the process that submitted them; keep the
        returned ``LLMBatch.Id`` and the requests to poll and collect results
        later. Pass the same ``response_schema`` used at submit time so
        results are formatted correctly.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support provider batch mode"
        )

    def call_batch(
        self,
        requests: list[LLMBatchRequest | list[LLMMessage] | LLMMessage],
        max_tokens: int | None = LLM_DEFAULT_MAX_TOKENS,
        response_schema: type[BaseModel] | None = None,
        poll_interval: float | None = None,
        timeout: float | None = None,
        return_exceptions: bool = False,
        **kwargs,
    ) -> list[LLMMessage | BaseException]:
        """Submit a provider batch and block until it completes.

        Returns one ``LLMMessage`` per request, in order. With
        ``return_exceptions=True`` failed requests appear as the raised
        exception; otherwise the first failure is raised after the batch
        finishes.
        """
        batch = self.create_batch(
            requests,
            max_tokens=max_tokens,
            response_schema=response_schema,
            **kwargs,
        )
        results = batch.wait(poll_interval=poll_interval, timeout=timeout)
        return self._unwrap_batch_results(results, return_exceptions)

    async def acall_batch(
        self,
        requests: list[LLMBatchRequest | list[LLMMessage] | LLMMessage],
        max_tokens: int | None = LLM_DEFAULT_MAX_TOKENS,
        response_schema: type[BaseModel] | None = None,
        poll_interval: float | None = None,
        timeout: float | None = None,
        return_exceptions: bool = False,
        **kwargs,
    ) -> list[LLMMessage | BaseException]:
        """Async ``call_batch``."""
        batch = await self.acreate_batch(
            requests,
            max_tokens=max_tokens,
            response_schema=response_schema,
            **kwargs,
        )
        results = await batch.await_completion(
            poll_interval=poll_interval, timeout=timeout
        )
        return self._unwrap_batch_results(results, return_exceptions)

    def _coerce_batch_requests(
        self,
        requests: list[LLMBatchRequest | list[LLMMessage] | LLMMessage],
    ) -> list[LLMBatchRequest]:
        out = []
        seen = set()
        for i, req in enumerate(requests):
            if not isinstance(req, LLMBatchRequest):
                req = LLMBatchRequest(Messages=req)
            if req.Custom_Id is None:
                req = req.model_copy(update={"Custom_Id": f"req-{i}"})
            if req.Custom_Id in seen:
                raise ValueError(
                    f"Duplicate Custom_Id {req.Custom_Id!r} in batch requests"
                )
            seen.add(req.Custom_Id)
            out.append(req)
        return out

    @staticmethod
    def _unwrap_batch_results(
        results: list[LLMBatchResult], return_exceptions: bool
    ) -> list[LLMMessage | BaseException]:
        out = []
        for res in results:
            if res.Error is not None:
                if not return_exceptions:
                    raise res.Error
                out.append(res.Error)
            else:
                out.append(res.Message)
        return out

    def _validate_response_model(self, formatted_output: LLMMessage):
        api_model_name_parsed = self._parse_model_name_string(self.Model.Api_Model_Name)
        if api_model_name_parsed is None:
            raise ValueError(f"Api_Model_Name is not set for {self.Model.Name}")
        if formatted_output.ResponseModel is None:
            self.logger.warning(
                "Couldn't retrieve response model name from formatted response "
                f" for {self.Model.Name}"
            )
        elif formatted_output.ResponseModel != api_model_name_parsed:
            if formatted_output.ResponseModel.startswith(api_model_name_parsed):
                msg = (
                    f"Response model name ({formatted_output.ResponseModel}) "
                    "contains additional suffix to Api_Model_Name "
                    f"({api_model_name_parsed}) for {self.Model.Name}"
                )
                if self.response_model_validation_mode in (
                    ResponseValidationMode.ALLOW_PARTIAL,
                    ResponseValidationMode.ALLOW_ALL,
                ):
                    self.logger.warning(msg)
                else:
                    raise LLMResponseModelNameMismatch(msg)
            elif api_model_name_parsed.startswith(formatted_output.ResponseModel):
                msg = (
                    f"Api_Model_Name ({api_model_name_parsed}) "
                    "contains additional suffix to Response model name "
                    f"({formatted_output.ResponseModel}) for {self.Model.Name}"
                )
                if self.response_model_validation_mode in (
                    ResponseValidationMode.ALLOW_PARTIAL,
                    ResponseValidationMode.ALLOW_ALL,
                ):
                    self.logger.warning(msg)
                else:
                    raise LLMResponseModelNameMismatch(msg)
            else:
                msg = (
                    f"Response model name ({formatted_output.ResponseModel}) "
                    f"is different to Api_Model_Name ({api_model_name_parsed}) "
                    f"by more than just a suffix for {self.Model.Name}"
                )
                if self.response_model_validation_mode in (
                    ResponseValidationMode.STRICT,
                    ResponseValidationMode.ALLOW_PARTIAL,
                ):
                    raise LLMResponseModelNameMismatch(msg)
                else:
                    self.logger.warning(msg)

    @staticmethod
    def _parse_model_name_string(model_name: str | None):
        if not isinstance(model_name, str):
            return
        else:
            return model_name.split("/")[-1]

    def _proc_call_args(self, messages, max_tokens, response_schema, **kwargs):
        if isinstance(messages, LLMMessage):
            messages = [messages]
        if max_tokens is None:
            max_tokens = self.Token_Window - (self.count_tokens(messages) + 64)
        if self.Token_Limit_Completion is not None:
            max_tokens = min(max_tokens, self.Token_Limit_Completion)
        if self.Arg_Names is not None:
            kwargs[self.Arg_Names.Model] = self.Model.Api_Model_Name
            kwargs[self.Arg_Names.Max_Tokens] = max_tokens
            kwargs[self.Arg_Names.Messages] = self.format_messagelist(messages)
            if (
                self.Arg_Names.Response_Schema is not None
                and response_schema is not None
            ):
                kwargs[self.Arg_Names.Response_Schema] = response_schema
        return {**self.Model.Call_Args, **self.Defaults, **kwargs}

    def _call(self, *args, **kwargs):
        """Single synchronous API call, returning (response, latency).

        Retries are handled by the caller loop in call().
        """
        start_time = time.perf_counter()
        out = self.Func(*args, **kwargs)
        return out, time.perf_counter() - start_time

    async def _acall(self, *args, **kwargs):
        """Single asynchronous API call, returning (response, latency).

        Retries are handled by the caller loop in acall().
        """
        start_time = time.perf_counter()
        out = await self.AFunc(*args, **kwargs)
        return out, time.perf_counter() - start_time


class LiteralCaller(LLMCaller):
    def __init__(self, text: str):
        super().__init__(
            Model=LLMModelType(Name=None),
            Func=lambda: text,
            AFunc=self._literalafunc(text),
            Token_Window=0,
        )

    @staticmethod
    def _literalafunc(text):
        async def afunc():
            return text

        return afunc

    def format_message(self, message: LLMMessage):
        return super().format_message(message)

    def format_messagelist(self, messagelist: list[LLMMessage]):
        return super().format_messagelist(messagelist)

    def format_output(self, output: Any) -> LLMMessage:
        return LLMMessage(Role="assistant", Message=output)

    def tokenize(self, messagelist: list[LLMMessage]) -> list[int]:
        return super().tokenize(messagelist)


LLMMessage.model_rebuild()
LLMDocument.model_rebuild()
