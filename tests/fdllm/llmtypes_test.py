import pytest

import numpy as np
from PIL import Image
from fdllm.llmtypes import LLMMessage, LLMImage, OpenAIModelType

TEST_MESSAGE = LLMMessage(Role="user", Message="Test input")
TEST_IM_ARR = np.zeros((2048, 4096, 3))
TEST_IM = Image.fromarray(((TEST_IM_ARR) * 255).astype(np.uint8))


@pytest.mark.parametrize(
    "detail, expected", [("low", (512, 512)), ("high", (1536, 768))]
)
def test_llm_image(detail, expected):
    im = LLMImage(Img=TEST_IM, Detail=detail)
    assert im.Img.size == expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("gpt-4.1-mini", "gpt-4.1-mini"),
        ("models/gemini-2.5-flash", "models_gemini-2.5-flash"),
        ("azure:gpt 4o?", "azure_gpt_4o_"),
    ],
)
def test_model_slug(name, expected, monkeypatch):
    import fdllm.sysutils as sysutils

    monkeypatch.setitem(
        sysutils.MODELS,
        name,
        {"Api_Interface": "OpenAI", "Token_Window": 1000},
    )
    assert OpenAIModelType(Name=name).Slug == expected
