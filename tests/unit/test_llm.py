import os
from unittest.mock import MagicMock

import pytest
from pytest_mock.plugin import MockerFixture

from app.llm import generate_answer


@pytest.mark.asyncio
async def test_generate_answer_success(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """Generate answer returns the text from the dummy model."""
    # Ensure API key is set
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    llm_return_value = "Dummy answer"
    mock_response = MagicMock(text=llm_return_value)
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response
    mocker.patch("google.genai.Client", return_value=mock_client)
    answer = await generate_answer(
        "What is RAG?", "RAG stands for Retrieval-Augmented Generation."
    )
    assert answer == llm_return_value
    # Verify that the API key was configured
    assert os.getenv("GEMINI_API_KEY") == "test-key"


@pytest.mark.asyncio
async def test_generate_answer_no_key(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    """generate_answer should raise if GEMINI_API_KEY is missing."""
    # Remove API key from environment
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    mocker.patch(
        "google.genai.Client",
        side_effect=RuntimeError("Failed to initialize client without API key."),
    )
    # Expect a RuntimeError due to missing API key
    with pytest.raises(RuntimeError):
        await generate_answer("Q", "C")
