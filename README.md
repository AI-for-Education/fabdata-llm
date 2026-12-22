[![codecov](https://codecov.io/gh/AI-for-Education/fabdata-llm/graph/badge.svg)](https://codecov.io/gh/AI-for-Education/fabdata-llm)
[![Tests](https://github.com/AI-for-Education/fabdata-llm/actions/workflows/test.yml/badge.svg)](https://github.com/AI-for-Education/fabdata-llm/actions/workflows/test.yml)

## Introduction

FabData-LLM is a Python package that provides a set of high-level abstractions around various LLM API providers. It currently covers OpenAI, Azure OpenAI, Anthropic, Azure Mistral AI, Google Vertex, Google GenAI, and Amazon Bedrock. It can also use any models exposed via an OpenAI compatible API (e.g. OpenRouter, FireWorks, etc.).  

### Why you might consider using this

- You want to create a chatbot with stored history and automatic history token management in 3 lines of code:

    ```python
    # GPT-4o Mini
    from fdllm import get_caller
    from fdllm.chat import ChatController

    chatter = ChatController(Caller=get_caller("gpt-4o-mini-2024-07-18"))
    
    inmsg, outmsg = chatter.chat("Hello there")
    print(outmsg)
    ```

    ```python
    # Claude 3.5 Sonnet
    from fdllm import get_caller
    from fdllm.chat import ChatController

    chatter = ChatController(Caller=get_caller("claude-3-5-sonnet-20241022"))

    inmsg, outmsg = chatter.chat("Hello there")
    print(outmsg)
    ```

    ```python
    # GPT-4o with images
    from fdllm import get_caller
    from fdllm.chat import ChatController

    chatter = ChatController(Caller=get_caller("gpt-4o-2024-08-06"))

    ### load images here into a list of PIL Images
    # images : List[PIL.Image.Image]

    inmsg, outmsg = chatter.chat(
        "Hello there, can you compare these images for me",
        images=images,
        detail="high"
    )
    print(outmsg)
    ```

    - Customize system message placement (multiple system messages can lead to improved robustness against jailbreaks, for example)

        ```python
        from fdllm import get_caller
        from fdllm.chat import ChatController

        chatter = ChatController(
            Caller=get_caller("gpt-4o-2024-08-06"),
            Sys_Msg={
                0: "This will appear at the start of the conversation",
                -1: "This will appear at the end of the conversation, after the user chat input",
                -2: "This will appear at the end of the conversation, before the user chat input"
            }
        )
        ```
        NOTE: This feature is not supported for Anthropic models, as they only accept a single system message. Setting any `Sys_Msg` key other than `0` will cause a `ValueError` at chat time with Anthropic callers
- You want to easily write new tools with code and definition schema all encapsulated in a single object, and call logic (including parallel calls and chaining of sequential calls) and parameter validation all handled automatically during chat. 

    One of the major inconveniences with writing tools is that the tool definition schemas and the actual functions that they call aren't connected to each other in any way. The `Tool` class in FabData-LLM brings the two things together in a single object. Tool definition schemas are automatically generated from the tool's parameters according to different formats (currently only supports OpenAI's and Anthropic's formats), and tool execution is wrapped in parameter validation steps. This makes debugging easier as you can more easily identify formatting errors in tool call instructions returned by LLMs.

    The `ToolUsePlugin` class lets you connect a tool or set of tools to a `ChatController` object. It automatically handles all of the logic of passing tool definition schemas, intercepting tool call instructions, executing tool calls, and communicating the results back to the LLM. Parallel tool calls and sequential tool calls are also handled automatically. It currently supports all tool-enabled models from OpenAI and Anthropic. Any custom models from the OpenAI or Anthropic families that are known to support tool use can be used if set with the parameter `Tool_Use: True` in the model config file.

    ```python
    from fdllm import get_caller
    from fdllm.chat import ChatController
    from fdllm.tooluse import ToolUsePlugin, Tool, ToolParam

    class TestTool1(Tool):
        name = "mul"
        description = "Multiply 2 numbers"
        params = {
            "x": ToolParam(type="number", required=True),
            "y": ToolParam(type="number", required=True),
        }

        def execute(self, **params):
            res = params["x"] * params["y"]
            return f"{res :.4f}"

        async def aexecute(self, **params):
            return self.execute()
    

    class TestTool2(Tool):
        name = "add"
        description = "Add 2 numbers"
        params = {
            "x": ToolParam(type="number", required=True),
            "y": ToolParam(type="number", required=True),
        }

        def execute(self, **params):
            res = params["x"] + params["y"]
            return f"{res :.4f}"

        async def aexecute(self, **params):
            return self.execute()
    

    chatter = ChatController(Caller=get_caller("gpt-4o-2024-08-06"),)
    chatter.register_plugin(
        ToolUsePlugin(Tools=[TestTool1(), TestTool2()])
    )

    inmsg, outmsg = chatter.chat("(pi * 5.4) + (6 * e)")
    print(outmsg)

    # view the chat history, including the chain of tool calls
    print(chatter.History)

    # view the history of only the last conversational event (i.e. from user input to final response)
    print(chatter.recent_history)

    # view only the tool calls from the last conversational event (i.e. from user input to final response)
    print(chatter.recent_tool_calls)

    # view only the tool call responses from the last conversational event (i.e. from user input to final response)
    print(chatter.recent_tool_responses)
    ```

    - See [**FabData-LLM-retrieval**](https://github.com/AI-for-Education/fabdata-llm-retrieval) for a more complex example of `ToolUsePlugin` for implementing a Retrieval-Augmented Generation system

    - As well as the provided `ToolUsePlugin`, create other types of plugin with the ```ChatPlugin``` abstract base class. Registered plugins have the ability to intercept and modify both user inputs and Caller responses during chat sessions, make their own LLM API calls, and mutate the state of the ChatController object

- You want to switch between OpenAI API and multiple different Azure OpenAI endpoints without having to change global environment variable configurations and without having to deal with variations between the two APIs

    - Fabdata-LLM allows you to register custom model configurations in a YAML file, with individual endpoints, API keys, and other client arguments for each model. Models must have a unique name and can be entered either in a top level `models:` key, or in other arbitrary top-level keys for which child `models:` inherit the settings from the block. 

        ```yaml
        models:
            # this list defines individual models
            # every model must have Api_Interface and Token_Window defined
            gpt-4o:
                Api_Interface: OpenAI
                Token_Window: 128000
                Token_Limit_Completion: 16384
                Tool_Use: True
                Vision: True
        
        Fireworks:
            # these parameters will apply to models listed in models: of this block
            # individual models can overwrite these settings
            Api_Interface: OpenAI
            Max_Token_Arg_Name: max_tokens
            Token_Window: 128000
            Api_Key_Env_Var: FIREWORKS_API_KEY
            Client_Args:
                base_url: https://api.fireworks.ai/inference/v1
            models:
                fw-llama-v3p2-1b-instruct:
                Api_Model_Name: accounts/fireworks/models/llama-v3p2-1b-instruct
        
        AzureDeployments:
            Client_Args:
                api_version: 2023-09-15-preview
            models:
                my_azure_openai_deployment_1:
                    Token_Window: 8192
                    Api_Key_Env_Var: AZURE_DEPLOYMENT1_API_KEY
                    Client_Args:
                        azure_endpoint: https://my-endpoint-1.openai.azure.com
                my_azure_openai_deployment_1:
                    Token_Window: 8192
                    Client_Args:
                        azure_endpoint: https://my-endpoint-1.openai.azure.com
                        api_key: my_azure_openai_api_key2
        ```

    - See `model_config_template.yaml ` for an overview of supported settings
    - WARNING: As with any plain text file containing API keys (such as a .env file), you should definitely not commit these files into any code repositories or otherwise share in an unsecured manner

    - After registering a custom model file, you can simply refer to the custom models by name when creating the LLMCaller object

        ```python
        from fdllm import get_caller
        from fdllm.sysutils import register_models
        
        register_models("/path/to/my/custom/models.yaml")

        caller = get_caller("my_azure_deployment_1")
        ```

    - Custom model configurations are deep-merged with the base model configuration, allowing you to set only a subset of custom values for an existing model (e.g. setting the individual API keys for gpt-3.5-turbo in the above example)
    - You can still use global environment variables if you prefer. The following environment variables will be recognised, by default, but custom environment variables can be specified for individual models with the `Api_Key_Env_Var` setting:

        ```env
        # will apply globally to all models that use the OpenAI API
            OPENAI_API_KEY
        # Azure OpenAI API
            AZURE_OPENAI_API_KEY
            AZURE_OPENAI_ENDPOINT
            OPENAI_API_VERSION
        # Anthropic API
            ANTHROPIC_API_KEY
        # Google Gen AI API
            GEMINI_API_KEY
        # Amazon Bedrock API
            AWS_API_KEYS
            # this variable should contain both "aws_access_key_id" and 
            # "aws_secret_access_key" separated by a space
        # Mistral API
            MISTRAL_API_KEY
        ```

- You want all of this functionality in both sync and async applications
    - All LLMCaller objects have two call methods: ```call``` and ```acall```
    - ChatController object has two chat methods: ```chat``` and ```achat```

- You want to run many calls at once
    - ```create_batch```/```call_batch``` submit requests to the provider batch APIs of OpenAI, Anthropic and Google GenAI (typically ~50% cheaper, results within ~24h) — see [Batch mode](#batch-mode)

- You want to use well-tested code
    - FabData-LLM currently has over 80% branch coverage in pytest

## How to use

### Installation

The easiest way to install is to use the dedicated conda environment provided in ```environment.yml```:

```shell
conda env create -f environment.yml
```

This creates a conda environment called ```fabdata-llm``` and installs the package along with dependencies inside it. See [Miniconda install](https://docs.conda.io/projects/miniconda/en/latest/miniconda-install.html) for instructions on how to install conda if you don't already have it installed and [conda's user guide](https://docs.conda.io/projects/conda/en/latest/user-guide/index.html) for a more general guide to using conda.

You can also install into any existing python (3.10, or 3.11) environment by running:

```shell
pip install .
```

from inside the repository directory. If you encounter any dependency clashes then please feel free to report in the discussion and we will see if we can loosen any of the dependency restrictions.

If you wish to add as a dependency to a project using uv package manager:

```shell
uv add git+https://github.com/AI-for-Education/fabdata-llm.git@main
```

### Development with uv

For normal development, run commands against the committed lockfile without allowing uv to update it:

```shell
uv sync --frozen
uv run --frozen pytest
```

Run live integration tests with provider API keys already present in the environment:

```shell
uv run --frozen pytest -m integration tests/fdllm/integration -q
```

For local integration testing, keep API keys in an uncommitted `.env` file and let uv load it for the test command:

```shell
uv run --frozen --env-file .env pytest -m integration tests/fdllm/integration -q
```

To intentionally refresh dependencies while avoiding packages published in the last 7 days, update the lockfile with uv's `exclude-newer` option:

```shell
uv lock --exclude-newer "7 days"
uv sync --frozen
```

### Configuration

The package comes with a base model configuration which can be extended by user-provided custom configurations. You can get the base model configuration dictionary by:

```python
from fdllm.sysutils import list_models

models = list_models(full_info=True, base_only=True)
```

There are 5 categories of model (specified with the `Api_Interface` option):

- OpenAI
- Anthropic
- AzureOpenAI
- AzureMistralAI
- VertexAI

A full template for a custom model configuration file can be found here: [model template](model_config_template.yaml). All fields except for those marked required are optional and can be omitted. Once created, models in the custom configuration can be added to the set of useable models by:

```python
from fdllm.sysutils import register_models

register_models("/path/to/my/custom/models.yaml")
```

The configuration file is particularly useful for configuring other inference providers that provide OpenAI API compatible endpoints. For example, providers like Fireworks.ai or OpenRouter can be easily configured. It is also useful for supporting different Azure OpenAI deployments, with different endpoints and API keys. If you are only interested in setting global API keys for different providers, then the base model configuration is likely enough for your needs, and you can instead set the following environment variables:

```env
# will apply globally to all models that use the OpenAI API
    OPENAI_API_KEY
# will apply globally to all models that use the Azure OpenAI API
    AZURE_OPENAI_API_KEY
    AZURE_OPENAI_ENDPOINT
    OPENAI_API_VERSION
# will apply globally to all models that use the Anthropic API
    ANTHROPIC_API_KEY
# will apply globally to all models that use the Mistral API
    MISTRAL_API_KEY
```

To avoid storing API keys in config files, you can also have multiple keys stored in different environment variables (for example in a `.env` file), and specify the environment variable for each model with the `Api_Key_Env_Var` parameter (i.e. having a different environment variable for each Azure deployment).

### Usage

The [sandbox](./sandbox) folder contains examples of different use cases.

### Errors and Retries

`call()` and `acall()` send a request at most 8 times (`LLM_DEFAULT_MAX_RETRIES`). This is the only retry layer: the OpenAI and Anthropic SDK clients are created with `max_retries=0` (set `max_retries` in `Client_Args` to opt back into SDK retries). One exception: with `aiohttp` installed, google-genai re-sends async Gemini requests once by itself after a connection error (following a 1–10 s sleep), so such a call can send up to 2 requests per attempt.

A failed request is re-sent when:

- the connection failed, was reset or timed out;
- the HTTP status is 408, 409, 429 or 5xx (except OpenAI's `insufficient_quota` 429), unless the server's `x-should-retry` header says otherwise;
- Anthropic sends an `overloaded_error` or `api_error` event inside a stream;
- the response is unusable but may not be next time: `EmptyLLMResponse` (unless the token limit was hit) and `LLMProviderError`.

Other errors (e.g. 400, 401, 403, 404, `LLMContentFiltered`, `LLMProviderRejected`) are raised immediately. Between attempts the caller waits for the server's `Retry-After`/`retry-after-ms` (up to 60 s), otherwise with exponential backoff (1 s doubling to 60 s).

Provider SDK exceptions are raised as they are. fdllm's own errors all subclass `LLMResponseError` (a `ValueError`):

| Error | Meaning | Retried |
|---|---|---|
| `EmptyLLMResponse` | No text or tool calls in the response | Yes, unless the token limit was hit |
| `LLMContentFiltered` | Refusal, safety filter or guardrail | No |
| `InvalidProviderResponse` | Response shape fdllm cannot read | No |
| `LLMProviderError` | Provider reported an error inside an HTTP 200 response (e.g. OpenRouter), or partial output ended with `finish_reason: "error"` | Yes |
| `LLMProviderRejected` | As above, with a code a retry will not fix (e.g. 401, 402) | No |

The final exception carries `fdllm_attempts` (requests sent) and `fdllm_retries_exhausted` (`True` if the call gave up only because it ran out of attempts):

```python
try:
    caller.call("Hello")
except Exception as e:
    print(getattr(e, "fdllm_attempts", None), getattr(e, "fdllm_retries_exhausted", None))
```

### Batch mode

`create_batch()` submits a list of requests to the provider's asynchronous batch endpoint — usually billed at ~50% price with results delivered within ~24 hours. Supported for `OpenAICaller` (chat and completions endpoints), `ClaudeCaller` and `GoogleGenAICaller`; other callers raise `NotImplementedError`.

The intended usage is two separate steps: one command builds prompts and submits the job, another polls and processes the results — often hours later or on a different machine.

**Step 1 — submit.** Build the messages, call `create_batch`, then `batch.save()` persists everything needed to re-attach later (model name, batch id, requests, response schema). `max_tokens`/`response_schema`/call kwargs apply to every request, like `call()`:

```python
# submit.py
from fdllm import LLMMessage, get_caller

caller = get_caller("gpt-4.1-mini")
requests = [
    LLMMessage(Role="user", Message=f"What is {i} squared?")
    for i in range(100)
]

batch = caller.create_batch(requests, max_tokens=500, temperature=0)
batch.save("batch_job.json") # save this for later!
print("submitted", batch.Id)
```

**Step 2 — collect.** `fdllm.load_batch()` rebuilds the caller and re-attaches in one step. Check the status and process each `LLMBatchResult`, in submission order:

```python
# collect.py
from fdllm import LLMBatchStatus, load_batch

batch = load_batch("batch_job.json")

if batch.status() is not LLMBatchStatus.COMPLETED:
    print("still running:", batch.status())
    raise SystemExit

for res in batch.results(): 
    if res.Error is not None:
        print(res.Custom_Id, "failed:", res.Error)
    else:
        print(res.Custom_Id, res.Message.Message)
```

Alternatively, block in the collector with `batch.wait(poll_interval=60, timeout=3600)`, or `batch.cancel()` to abort the job. `load_batch(path, caller)` re-uses an existing caller instead of constructing one from the saved model name, and `caller.get_batch(batch_id, requests)` remains available for manual re-attachment (e.g. your own state store).

If the process can afford to wait inline, `call_batch()`/`acall_batch()` do the whole submit-and-wait in one step and return the unwrapped `LLMMessage` list (raising the first request error, unless `return_exceptions=True`):

```python
out = caller.call_batch(requests, poll_interval=60, timeout=3600)
# async: out = await caller.acall_batch(requests)
```

A `timeout` in `call_batch()` does not cancel the job. It keeps running (and billing) provider-side. `call_batch()`/`wait()` raise `LLMBatchTimeoutError` (a `TimeoutError`) that carries the batch handle, so the job can be saved and re-attached instead of lost:

```python
from fdllm import LLMBatchTimeoutError, load_batch

try:
    out = caller.call_batch(requests, timeout=3600)
except LLMBatchTimeoutError as e:
    e.batch.save("batch_job.json")   # poll later with load_batch("batch_job.json")
```

Each `LLMBatchResult` carries either `Message` or `Error`. Errors are `LLMProviderError`s with a `retryable` flag that follows the same rules as `call()` retries: transient outcomes (5xx, `batch_expired`, `batch_cancelled`, Anthropic `overloaded_error`/`rate_limit_error`, cancelled or expired requests) come back `retryable=True`; request rejections (`invalid_request_error`, `invalid_prompt`, `context_length_exceeded`, ...) come back `False`. A collector can therefore resubmit just the retryable failures.

Results are validated like `call()`: `response_schema` formats each response, and the response-model check (`response_model_validation_mode`) still runs — a response served by the wrong model, or one that cannot be parsed at all, becomes an `LLMResponseError` on that entry rather than an exception.

For OpenAI and Google GenAI, `results()` on a terminal job (expired, cancelled, failed) returns whatever partial output exists — finished requests come back as messages, the rest as retryable "no result" errors. `results()` still raises `LLMBatchError` while a job is running.

Some OpenAI-compatible providers expose the API interface without implementing the batch endpoint. `caller.check_batch_support()` (or `acheck_batch_support()`) pings the provider's read-only batch-list endpoint and returns a `BatchSupport` value: `SUPPORTED` when the route exists, `UNSUPPORTED` when the provider has no batch route (or the caller has no batch implementation), and `UNKNOWN` when the probe is inconclusive.

### Logging

FabData-LLM provides comprehensive logging for API calls and retry behavior. The library uses [Tenacity](https://tenacity.readthedocs.io/) for retry logic. By default, the library operates silently, but you can enable detailed logging for debugging and monitoring.

#### Basic Logging Setup

```python
import logging
from fdllm import get_caller

# Enable INFO level logging for fdllm only
logging.basicConfig(level=logging.WARNING)  # Keep other libraries quiet
logging.getLogger("fdllm").setLevel(logging.INFO)

caller = get_caller("gpt-4o-mini")
response = caller.call("Hello")  # Shows call completion info
```

#### Detailed Retry Logging

To see detailed retry behavior (failures, wait times, attempts):

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Enable DEBUG logging for detailed retry information
logging.getLogger("fdllm").setLevel(logging.DEBUG)

caller = get_caller("claude-3-5-sonnet")
# Now you'll see detailed logs for each attempt, including:
# - Call starts and completions
# - Retry attempts with error details
# - Wait times and attempt numbers
```

#### Per-Model Logging Control

You can control logging granularity for different models:

```python
import logging

logging.basicConfig(level=logging.WARNING)

# Different log levels for different models
logging.getLogger("fdllm.caller.gpt-4o-mini").setLevel(logging.INFO)
logging.getLogger("fdllm.caller.claude-3-5-sonnet").setLevel(logging.DEBUG)

# Only Claude will show detailed retry logs, GPT will show basic info
```

#### Log Levels

- **DEBUG**: Detailed call information, retry attempts, timing
- **INFO**: Basic call completions and important events  
- **WARNING**: Retry attempts and recoverable errors
- **ERROR**: Failed calls and serious issues
