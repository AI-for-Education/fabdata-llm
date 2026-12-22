"""
Tests for OpenAI caller including chat completions and legacy completions API.
Tests cover basic functionality, tools, images, special models, and metadata handling.
"""

import pytest
import json
from types import SimpleNamespace, GeneratorType
from unittest.mock import MagicMock, patch
from PIL import Image

from fdllm import OpenAICaller
from fdllm.openai.caller import OpenAICompletionsCaller
from fdllm.errors import (
    EmptyLLMResponse,
    LLMContentFiltered,
    LLMResponseModelNameMismatch,
)
from fdllm.llmtypes import LLMMessage, LLMToolCall, LLMImage, ResponseValidationMode
from fdllm.openai.tokenizer import tokenize_chatgpt_messages
from fdllm.tooluse import Tool, ToolParam

DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
MESSAGE_ROLES = ("user", "system", "assistant", "error")
TEST_MESSAGE_TEXT = "This is a test"
TEST_MESSAGE = {
    role: LLMMessage(Role=role, Message=("" if role == "error" else TEST_MESSAGE_TEXT))
    for role in MESSAGE_ROLES
}
TEST_MESSAGE_LIST = [TEST_MESSAGE[role] for role in ("system", "user", "assistant")]
TEST_RESULT_OPENAI = SimpleNamespace(
    choices=[SimpleNamespace(message=SimpleNamespace(content=TEST_MESSAGE_TEXT))],
    model=DEFAULT_OPENAI_MODEL,
)
TEST_MODELS = ["gpt-4.1-mini"]
TEST_VISION_MODELS = ["gpt-4.1"]


# ===== Basic OpenAICaller Tests =====


@pytest.mark.parametrize("model", TEST_MODELS)
def test_init_openai(model):
    OpenAICaller(model=model)


@pytest.mark.parametrize("model", TEST_VISION_MODELS)
def test_init_openaivision(model):
    OpenAICaller(model=model)


@pytest.mark.parametrize(
    "role, expected",
    [
        (role, {"role": role, "content": message.Message})
        for role, message in TEST_MESSAGE.items()
    ],
)
def test_format_message_openai(role, expected):
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    assert caller.format_message(TEST_MESSAGE[role]) == expected


def test_format_messagelist_openai():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    out = caller.format_messagelist(TEST_MESSAGE_LIST)
    expected = [caller.format_message(message) for message in TEST_MESSAGE_LIST]
    assert out == expected


def test_format_output_openai():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    out = caller.format_output(TEST_RESULT_OPENAI)
    assert isinstance(out, LLMMessage)


def test_tokenize_openai():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.Model.Vision = False  # Exercise non-vision tokenization path
    out = len(caller.tokenize(TEST_MESSAGE_LIST))
    expected = len(
        tokenize_chatgpt_messages(caller.format_messagelist(TEST_MESSAGE_LIST))[0]
    )
    assert out == expected


# ===== Tool Handling Tests =====


def test_format_message_tool_role():
    """Test formatting of messages with tool role"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)

    tool_calls = [
        LLMToolCall(
            ID="call_123",
            Name="get_weather",
            Args={"city": "NYC"},
            Response='{"temp": 72}',
        ),
        LLMToolCall(
            ID="call_456", Name="get_time", Args={}, Response='{"time": "12:00"}'
        ),
    ]

    message = LLMMessage(Role="tool", ToolCalls=tool_calls)
    result = caller.format_message(message)

    assert isinstance(result, list)
    assert len(result) == 2
    assert result[0] == {
        "role": "tool",
        "tool_call_id": "call_123",
        "name": "get_weather",
        "content": '{"temp": 72}',
    }
    assert result[1] == {
        "role": "tool",
        "tool_call_id": "call_456",
        "name": "get_time",
        "content": '{"time": "12:00"}',
    }


def test_format_message_assistant_tool_calls():
    """Test formatting of assistant messages with tool calls"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)

    tool_calls = [
        LLMToolCall(ID="call_789", Name="search", Args={"query": "test"}),
    ]

    message = LLMMessage(Role="assistant", ToolCalls=tool_calls)
    result = caller.format_message(message)

    assert result == {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_789",
                "type": "function",
                "function": {"arguments": "{'query': 'test'}", "name": "search"},
            }
        ],
    }


def test_format_tool():
    """Test format_tool method"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)

    # Create a mock tool
    class TestTool(Tool):
        name = "test_tool"
        description = "A test tool"
        params = {
            "param1": ToolParam(
                type="string", description="First param", required=True
            ),
            "param2": ToolParam(type="integer", description="Second param", default=42),
        }

        def execute(self, **params):
            return "result"

        async def aexecute(self, **params):
            return "result"

    tool = TestTool()
    result = caller.format_tool(tool)

    assert result == {
        "type": "function",
        "function": {
            "name": "test_tool",
            "description": "A test tool",
            "parameters": {
                "type": "object",
                "properties": {
                    "param1": {"type": "string", "description": "First param"},
                    "param2": {"type": "integer", "description": "Second param"},
                },
                "required": ["param1"],
            },
        },
    }


def test_format_messagelist_with_tool_messages():
    """Test format_messagelist with tool messages that get extended"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)

    tool_calls = [
        LLMToolCall(ID="call_1", Name="tool1", Response="result1"),
        LLMToolCall(ID="call_2", Name="tool2", Response="result2"),
    ]

    messages = [
        LLMMessage(Role="user", Message="test"),
        LLMMessage(Role="tool", ToolCalls=tool_calls),
    ]

    result = caller.format_messagelist(messages)

    # Should have 3 messages total: 1 user + 2 tool results
    assert len(result) == 3
    assert result[0] == {"role": "user", "content": "test"}
    assert result[1]["role"] == "tool"
    assert result[2]["role"] == "tool"


# ===== Image Handling Tests =====


def test_format_message_with_images():
    """Test formatting of user messages with images"""
    caller = OpenAICaller(model="gpt-4.1")  # Vision model

    # Create a simple test image
    img = Image.new("RGB", (10, 10), color="red")
    llm_image = LLMImage(Img=img, Detail="high")

    message = LLMMessage(
        Role="user", Message="What's in this image?", Images=[llm_image]
    )
    result = caller.format_message(message)

    assert result["role"] == "user"
    assert isinstance(result["content"], list)
    assert len(result["content"]) == 2  # image + text
    assert result["content"][0]["type"] == "image_url"
    assert result["content"][0]["image_url"]["detail"] == "high"
    assert result["content"][1] == {"type": "text", "text": "What's in this image?"}


def test_format_message_with_image_url():
    """Test formatting with image URL"""
    caller = OpenAICaller(model="gpt-4.1")  # Vision model

    llm_image = LLMImage(Url="https://example.com/image.png", Detail="low")
    message = LLMMessage(Role="user", Message="Analyze", Images=[llm_image])
    result = caller.format_message(message)

    assert result["content"][0]["image_url"]["url"] == "https://example.com/image.png"
    assert result["content"][0]["image_url"]["detail"] == "low"


def test_format_message_images_non_vision_model():
    """Test that images raise error for non-vision models"""
    caller = OpenAICaller(model="gpt-4.1-mini")
    caller.Model.Vision = False  # Force non-vision behavior

    img = Image.new("RGB", (10, 10))
    llm_image = LLMImage(Img=img)
    message = LLMMessage(Role="user", Message="test", Images=[llm_image])

    with pytest.raises(NotImplementedError, match="doesn't support images"):
        caller.format_message(message)


def test_tokenize_with_vision():
    """Test tokenization for vision models with images"""
    caller = OpenAICaller(model="gpt-4.1")  # Vision model

    img = Image.new("RGB", (100, 100))
    llm_image = LLMImage(Img=img, Detail="low")

    messages = [LLMMessage(Role="user", Message="What's this?", Images=[llm_image])]

    tokens = caller.tokenize(messages)

    # Should return a list (None tokens for text + image tokens)
    assert isinstance(tokens, list)
    # Should have tokens for both text and image
    assert len(tokens) > 0


# ===== Special Model Handling Tests =====


@pytest.mark.parametrize(
    "model_name",
    [
        "o1-2024",
        "o1",
        "o3-mini",
    ],
)
def test_format_message_reasoning_models_system_to_developer(model_name):
    """Test o1/o3 reasoning models convert system role to developer"""
    caller = OpenAICaller(model="gpt-4.1-mini")
    caller.Model.Name = model_name

    message = LLMMessage(Role="system", Message="You are a helpful assistant")
    result = caller.format_message(message)

    assert result["role"] == "developer"
    assert result["content"] == "You are a helpful assistant"


# ===== Token Usage & Metadata Tests =====


def test_format_output_with_usage_and_reasoning_tokens():
    """Test format_output with reasoning tokens"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)

    # Mock output with reasoning tokens
    output = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Test response"),
                logprobs={"token_logprobs": [0.1, 0.2]},
            )
        ],
        usage=SimpleNamespace(
            total_tokens=100,
            completion_tokens=50,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=20),
        ),
    )

    result = caller.format_output(output, latency=1.5)

    assert isinstance(result, LLMMessage)
    assert result.Message == "Test response"
    assert result.TokensUsed == 100
    assert result.TokensUsedCompletion == 50
    assert result.TokensUsedReasoning == 20
    assert result.LogProbs is not None
    assert result.Latency == 1.5


def test_format_output_without_reasoning_tokens():
    """Test format_output without completion_tokens_details"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)

    output = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content="Test"), logprobs=None)
        ],
        usage=SimpleNamespace(
            total_tokens=50,
            completion_tokens=25,
            # No completion_tokens_details
        ),
    )

    result = caller.format_output(output)

    assert result.TokensUsedReasoning is None


def test_format_output_with_tool_calls():
    """Test format_output with tool calls in response"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)

    output = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="call_abc",
                            function=SimpleNamespace(
                                name="get_data", arguments='{"param": "value"}'
                            ),
                        )
                    ],
                ),
                logprobs=None,
            )
        ],
        usage=SimpleNamespace(
            total_tokens=75, completion_tokens=25, completion_tokens_details=None
        ),
    )

    result = caller.format_output(output, latency=2.0)

    assert isinstance(result, LLMMessage)
    assert result.Role == "assistant"
    assert result.ToolCalls is not None
    assert len(result.ToolCalls) == 1
    assert result.ToolCalls[0].ID == "call_abc"
    assert result.ToolCalls[0].Name == "get_data"
    assert result.ToolCalls[0].Args == {"param": "value"}
    assert result.Latency == 2.0


def test_format_output_with_whitespace_and_tool_call():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    output = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=" \n",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_abc",
                            function=SimpleNamespace(
                                name="get_data", arguments='{"param": "value"}'
                            ),
                        )
                    ],
                ),
                logprobs=None,
            )
        ],
        usage=None,
    )

    result = caller.format_output(output)

    assert result.ToolCalls == [
        LLMToolCall(ID="call_abc", Name="get_data", Args={"param": "value"})
    ]


def test_format_output_invalid():
    """Test format_output with invalid output"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)

    # Output with neither content nor tool_calls
    output = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=None), logprobs=None
            )
        ],
        usage=SimpleNamespace(total_tokens=10, completion_tokens=5),
    )

    with pytest.raises(ValueError, match="Output must be either content or tool call"):
        caller.format_output(output)


@pytest.mark.parametrize("choices", [[], None], ids=["empty", "none"])
def test_format_output_no_choices(choices):
    """Test format_output with an empty or missing choices list"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)

    output = SimpleNamespace(
        choices=choices,
        id="chatcmpl-1",
        usage=SimpleNamespace(total_tokens=10, completion_tokens=0),
    )

    with pytest.raises(EmptyLLMResponse, match="no choices") as exc_info:
        caller.format_output(output)

    err = exc_info.value
    assert err.retryable is True
    assert err.metadata == {
        "provider": "openai",
        "model": DEFAULT_OPENAI_MODEL,
        "response_id": "chatcmpl-1",
        "usage": {"completion_tokens": 0, "total_tokens": 10},
        "retryable": True,
    }


@pytest.mark.parametrize(
    "message, finish_reason, error_cls, retryable",
    [
        (
            SimpleNamespace(content=None, tool_calls=None, refusal="I can't help"),
            "stop",
            LLMContentFiltered,
            False,
        ),
        (
            SimpleNamespace(content=None, tool_calls=None),
            "content_filter",
            LLMContentFiltered,
            False,
        ),
        (
            SimpleNamespace(content=None, tool_calls=None),
            "length",
            EmptyLLMResponse,
            False,
        ),
    ],
    ids=["refusal", "content_filter", "length"],
)
def test_format_output_empty_message_classification(
    message, finish_reason, error_cls, retryable
):
    """Test empty messages are classified by refusal / finish_reason"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)

    output = SimpleNamespace(
        choices=[
            SimpleNamespace(message=message, logprobs=None, finish_reason=finish_reason)
        ],
        usage=None,
    )

    with pytest.raises(error_cls) as exc_info:
        caller.format_output(output)

    err = exc_info.value
    assert type(err) is error_cls
    assert err.retryable is retryable
    assert err.stop_reason == finish_reason
    # the refusal text is model output and must not leak into logs
    assert "I can't help" not in str(err)


@pytest.mark.parametrize(
    "message",
    [
        SimpleNamespace(content="", tool_calls=None),
        SimpleNamespace(content=" \n", tool_calls=None),
        SimpleNamespace(content=None, tool_calls=None),
        SimpleNamespace(content=None, tool_calls=[]),
    ],
    ids=["empty_str", "whitespace", "none", "empty_tool_calls"],
)
@pytest.mark.parametrize(
    "finish_reason, retryable", [("stop", True), ("length", False)]
)
def test_format_output_empty_message(message, finish_reason, retryable):
    """Test blank content / empty tool_calls raise instead of returning a message"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)

    output = SimpleNamespace(
        choices=[
            SimpleNamespace(message=message, logprobs=None, finish_reason=finish_reason)
        ],
        usage=None,
    )

    with pytest.raises(EmptyLLMResponse) as exc_info:
        caller.format_output(output)

    err = exc_info.value
    assert type(err) is EmptyLLMResponse
    assert err.retryable is retryable
    assert err.stop_reason == finish_reason


def test_format_output_generator():
    """Test format_output with generator type"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)

    def gen():
        yield "test"

    generator = gen()
    result = caller.format_output(generator)

    assert isinstance(result, GeneratorType)


# ===== Response Model Name Validation Tests =====

@pytest.mark.parametrize(
    "match_type",
    ["match", "response_model_suffix", "api_model_suffix", "mismatch"],
)
@pytest.mark.parametrize(
    "response_validation_mode",
    [
        ResponseValidationMode.STRICT,
        ResponseValidationMode.ALLOW_PARTIAL,
        ResponseValidationMode.ALLOW_ALL,
    ],
)
def test_response_model_validation(match_type, response_validation_mode):
    """Test response model validation modes against different possible mismatches"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.response_model_validation_mode = response_validation_mode
    output = TEST_RESULT_OPENAI
    api_model_name = caller._parse_model_name_string(caller.Model.Api_Model_Name)
    if match_type == "match":
        output.model = api_model_name
    elif match_type == "response_model_suffix":
        output.model = f"{api_model_name}_suffix"
    elif match_type == "api_model_suffix":
        output.model = api_model_name[:-2]
    elif match_type == "mismatch":
        output.model = api_model_name[:-2][2:]

    formatted_output = caller.format_output(output)
    assert isinstance(formatted_output, LLMMessage)

    if (
        response_validation_mode == ResponseValidationMode.ALLOW_ALL
        or match_type == "match"
        or (
            response_validation_mode == ResponseValidationMode.ALLOW_PARTIAL
            and match_type in ("response_model_suffix", "api_model_suffix")
        )
    ):
        caller._validate_response_model(formatted_output)
        return
    else:
        try:
            caller._validate_response_model(formatted_output)
            raise ValueError()
        except LLMResponseModelNameMismatch as err:
            assert err.retryable is False
        except Exception:
            raise


# ===== _proc_call_args Tests =====


def test_proc_call_args_with_response_schema():
    """Test _proc_call_args with response_schema"""
    from pydantic import BaseModel

    class ResponseSchema(BaseModel):
        result: str

    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    messages = [LLMMessage(Role="user", Message="test")]

    # Mock the type_to_response_format_param function
    with patch("fdllm.openai.caller.type_to_response_format_param") as mock_convert:
        mock_convert.return_value = {"type": "json_schema", "json_schema": {}}

        kwargs = caller._proc_call_args(messages, 100, ResponseSchema)

        mock_convert.assert_called_once_with(ResponseSchema)
        assert "response_format" in kwargs


def test_proc_call_args_extra_body_merge():
    """Test _proc_call_args merging extra_body"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.Model.Extra_Body = {"default_key": "default_value"}

    messages = [LLMMessage(Role="user", Message="test")]

    kwargs = caller._proc_call_args(
        messages, 100, None, extra_body={"custom_key": "custom_value"}
    )

    assert "extra_body" in kwargs
    assert kwargs["extra_body"]["default_key"] == "default_value"
    assert kwargs["extra_body"]["custom_key"] == "custom_value"


def test_proc_call_args_extra_body_default():
    """Test _proc_call_args with default extra_body"""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.Model.Extra_Body = {"key": "value"}

    messages = [LLMMessage(Role="user", Message="test")]

    kwargs = caller._proc_call_args(messages, 100, None)

    assert kwargs["extra_body"] == {"key": "value"}


# ===== OpenAICompletionsCaller Tests =====


def test_completions_caller_init():
    """Test OpenAICompletionsCaller initialization"""
    # This will test with a mock completions model
    with patch("fdllm.openai.caller.OpenAI"):
        with patch("fdllm.openai.caller.AsyncOpenAI"):
            # We need to register a completions model
            caller = OpenAICompletionsCaller(model="text-davinci-003")

            assert caller.Arg_Names.Messages == "prompt"
            assert caller.Arg_Names.Response_Schema is None


def test_completions_caller_invalid_model():
    """Test OpenAICompletionsCaller with non-completions model"""
    with pytest.raises(ValueError, match="not supported for completions API"):
        OpenAICompletionsCaller(model="gpt-4.1-mini")


def test_completions_format_message_system():
    """Test completions format_message for system role"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    message = LLMMessage(Role="system", Message="You are helpful")
    result = caller.format_message(message)

    assert result == "You are helpful\n"


def test_completions_format_message_user():
    """Test completions format_message for user role"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    message = LLMMessage(Role="user", Message="Hello")
    result = caller.format_message(message)

    assert result == "Hello\n"


def test_completions_format_message_user_with_images():
    """Test completions format_message rejects images"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    img = Image.new("RGB", (10, 10))
    llm_image = LLMImage(Img=img)
    message = LLMMessage(Role="user", Message="test", Images=[llm_image])

    with pytest.raises(NotImplementedError, match="Images are not supported"):
        caller.format_message(message)


def test_completions_format_message_assistant_with_tool_calls():
    """Test completions format_message with tool calls"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    tool_calls = [
        LLMToolCall(ID="1", Name="tool1", Args={"x": 1}, Response="result1"),
        LLMToolCall(ID="2", Name="tool2", Args={"y": 2}),
    ]

    message = LLMMessage(
        Role="assistant", ToolCalls=tool_calls, Message="Calling tools"
    )
    result = caller.format_message(message)

    assert "Calling tools" in result
    assert 'tool1({"x": 1}) -> result1' in result
    assert 'tool2({"y": 2})' in result


def test_completions_format_message_assistant_tool_calls_no_message():
    """Test completions format_message with tool calls but no message"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    tool_calls = [LLMToolCall(ID="1", Name="tool", Args={})]
    message = LLMMessage(Role="assistant", ToolCalls=tool_calls)

    result = caller.format_message(message)

    assert result == "tool({})\n"


def test_completions_format_message_assistant_no_tool_calls():
    """Test completions format_message for assistant without tool calls"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    message = LLMMessage(Role="assistant", Message="This is a response")
    result = caller.format_message(message)

    assert result == "This is a response\n"


def test_completions_format_message_other_role():
    """Test completions format_message for other roles"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    # Test with an error role or any other role
    message = LLMMessage(Role="error", Message="An error occurred")
    result = caller.format_message(message)

    assert result == "An error occurred\n"


def test_completions_format_message_tool_role():
    """Test completions format_message for tool role"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    tool_calls = [
        LLMToolCall(ID="1", Name="tool1", Response="result1"),
        LLMToolCall(ID="2", Name="tool2", Response="result2"),
    ]

    message = LLMMessage(Role="tool", ToolCalls=tool_calls)
    result = caller.format_message(message)

    assert "Tool Result (tool1): result1" in result
    assert "Tool Result (tool2): result2" in result


def test_completions_format_messagelist():
    """Test completions format_messagelist"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    messages = [LLMMessage(Role="user", Message="Hello")]
    result = caller.format_messagelist(messages)

    assert result == "Hello\n"


def test_completions_format_messagelist_multiple_messages():
    """Test completions format_messagelist rejects multiple messages"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    messages = [
        LLMMessage(Role="user", Message="First"),
        LLMMessage(Role="assistant", Message="Second"),
    ]

    with pytest.raises(ValueError, match="only supports one message"):
        caller.format_messagelist(messages)


def test_completions_format_output():
    """Test completions format_output"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    output = SimpleNamespace(choices=[SimpleNamespace(text="Completion result")])

    result = caller.format_output(output, latency=1.0)

    assert isinstance(result, LLMMessage)
    assert result.Role == "assistant"
    assert result.Message == "Completion result"
    assert result.Latency == 1.0


@pytest.mark.parametrize("choices", [[], None], ids=["empty", "none"])
def test_completions_format_output_no_choices(choices):
    """Test completions format_output with an empty or missing choices list"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    output = SimpleNamespace(choices=choices)

    with pytest.raises(EmptyLLMResponse, match="no choices") as exc_info:
        caller.format_output(output)
    assert exc_info.value.retryable is True


@pytest.mark.parametrize(
    "text", ["", " \n", None], ids=["empty_str", "whitespace", "none"]
)
@pytest.mark.parametrize(
    "finish_reason, retryable", [("stop", True), ("length", False)]
)
def test_completions_format_output_empty_text(text, finish_reason, retryable):
    """Test completions format_output raises on blank text"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    output = SimpleNamespace(
        choices=[SimpleNamespace(text=text, finish_reason=finish_reason)]
    )

    with pytest.raises(EmptyLLMResponse) as exc_info:
        caller.format_output(output)

    err = exc_info.value
    assert type(err) is EmptyLLMResponse
    assert err.retryable is retryable
    assert err.stop_reason == finish_reason


def test_completions_format_output_no_text():
    """Test completions format_output without text attribute"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    output = SimpleNamespace(choices=[SimpleNamespace(message="wrong")])

    with pytest.raises(ValueError, match="Unexpected completions API response format"):
        caller.format_output(output)


def test_completions_format_output_generator():
    """Test completions format_output with generator"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")

    def gen():
        yield "test"

    generator = gen()
    result = caller.format_output(generator)

    assert isinstance(result, GeneratorType)


def test_completions_proc_call_args_response_schema_error():
    """Test completions _proc_call_args rejects response_schema"""
    from pydantic import BaseModel

    class Schema(BaseModel):
        field: str

    caller = OpenAICompletionsCaller(model="text-davinci-003")
    messages = [LLMMessage(Role="user", Message="test")]

    with pytest.raises(NotImplementedError, match="Structured outputs.*not supported"):
        caller._proc_call_args(messages, 100, Schema)


def test_completions_proc_call_args_removes_tools():
    """Test completions _proc_call_args removes tool parameters"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")
    messages = [LLMMessage(Role="user", Message="test")]

    kwargs = caller._proc_call_args(
        messages, 100, None, tools=["tool1"], tool_choice="auto"
    )

    assert "tools" not in kwargs
    assert "tool_choice" not in kwargs


def test_completions_tokenize():
    """Test completions tokenize method"""
    caller = OpenAICompletionsCaller(model="text-davinci-003")
    messages = [LLMMessage(Role="user", Message="Hello")]

    tokens = caller.tokenize(messages)

    assert isinstance(tokens, list)
    assert len(tokens) > 0


# ===== Errors reported inside an HTTP 200 response (e.g. OpenRouter) =====

from fdllm.errors import LLMProviderError, LLMProviderRejected
from fdllm.openai.caller import _sdk_client_args


def _choice(content, finish_reason="stop", **extra):
    return SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=None, refusal=None),
        logprobs=None,
        finish_reason=finish_reason,
        **extra,
    )


@pytest.mark.parametrize(
    "error, error_cls, retryable",
    [
        ({"code": 502, "message": "Upstream error"}, LLMProviderError, True),
        ({"code": 429, "message": "Rate limited"}, LLMProviderError, True),
        ({"code": 401, "message": "Bad key"}, LLMProviderRejected, False),
        ({"code": 402, "message": "No credits"}, LLMProviderRejected, False),
        ({"message": "Something failed"}, LLMProviderError, True),
        ("plain string error", LLMProviderError, True),
    ],
)
def test_format_output_top_level_error(error, error_cls, retryable):
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    output = SimpleNamespace(id="gen-1", choices=None, usage=None, error=error)

    with pytest.raises(error_cls) as exc_info:
        caller.format_output(output)
    assert type(exc_info.value) is error_cls
    assert exc_info.value.retryable is retryable
    assert exc_info.value.response_id == "gen-1"


@pytest.mark.parametrize(
    "extra",
    [{"error": {"code": 502, "message": "Upstream error"}}, {}],
    ids=["with_choice_error", "finish_reason_only"],
)
def test_format_output_partial_text_with_error_raises(extra):
    """Partial output followed by a provider error must not be returned as a success."""
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    output = SimpleNamespace(
        id="gen-2", usage=None, choices=[_choice("The answer is", "error", **extra)]
    )

    with pytest.raises(LLMProviderError) as exc_info:
        caller.format_output(output)
    assert exc_info.value.retryable is True


@pytest.mark.parametrize(
    "error", [None, {}, {"message": "", "code": None}, ""], ids=["none", "empty", "blank", "empty_str"]
)
def test_format_output_ignores_empty_error_objects(error):
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    output = SimpleNamespace(id="gen-3", usage=None, choices=[_choice("hello")], error=error)

    assert caller.format_output(output).Message == "hello"


def test_completions_format_output_top_level_error():
    caller = OpenAICompletionsCaller(model="text-davinci-003")
    output = SimpleNamespace(choices=None, error={"code": 503, "message": "Unavailable"})

    with pytest.raises(LLMProviderError) as exc_info:
        caller.format_output(output)
    assert exc_info.value.retryable is True


def test_sdk_retries_disabled_unless_configured():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    assert caller.Func.__self__._client.max_retries == 0
    assert _sdk_client_args(SimpleNamespace(Client_Args={"max_retries": 3}))["max_retries"] == 3


def test_azure_caller_uses_same_client_args():
    """Azure deployments go through the same _sdk_client_args path."""
    caller = OpenAICaller("azure-gpt-test")
    assert caller.Func.__self__._client.max_retries == 0
    assert caller.AFunc.__self__._client.max_retries == 0


def test_azure_batch_uses_deployment_scoped_url():
    """Azure batch request lines and endpoint use /chat/completions."""
    import json as _json

    caller = OpenAICaller("azure-gpt-test")
    assert caller.Batch_Url == "/chat/completions"
    caller.Client = MagicMock()
    caller.Client.files.create.return_value = SimpleNamespace(id="file-1")
    caller.Client.batches.create.return_value = SimpleNamespace(id="batch_1")

    batch = caller.create_batch(
        [LLMMessage(Role="user", Message="hi")], max_tokens=10
    )

    _, file_kwargs = caller.Client.files.create.call_args
    line = _json.loads(file_kwargs["file"][1].decode())
    assert line["url"] == "/chat/completions"
    assert line["body"]["model"] == caller.Model.Api_Model_Name

    _, create_kwargs = caller.Client.batches.create.call_args
    assert create_kwargs["endpoint"] == "/chat/completions"
    assert batch.Id == "batch_1"


def test_batch_url_is_overridable():
    caller = OpenAICaller(DEFAULT_OPENAI_MODEL)
    caller.Batch_Url = "/chat/completions"
    assert caller.Batch_Url == "/chat/completions"
