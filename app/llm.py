"""LLM integration using Google's Gemini API.

Prompting strategy:
    - **Basic strategy:** Provide a system instruction that guides the
      model to answer questions using only the given context. The user
      prompt includes the retrieved text chunks followed by the
      question. This concise format keeps the conversation economical and
      is suitable for most straightforward queries.
    - **Advanced strategies (documented for future extension):**
      - *Few-shot prompting:* Include example question-answer pairs to
        demonstrate desired answer style or citation formatting.
      - *Chain-of-thought prompting:* Encourage the model to reason
        step-by-step (“Think step by step...”) before answering. This
        can improve factual accuracy at the cost of verbosity.
      - *Tool or function calling:* Define functions (e.g., calculators
        or database lookups) that the model can call during its
        response. Future versions of the Gemini API may support
        function calling similar to OpenAI's function calling feature.
      - *Citation prompts:* Ask the model to append citations to its
        answers (e.g., numbered references) so that the UI can map
        sources to retrieved context. This helps with transparency and
        trust.

The current implementation uses the basic strategy for simplicity. It
can be extended to support the advanced strategies by modifying the
`_build_prompt` function and parsing the model's response accordingly.
"""

from google import genai

from app.config import GEMINI_API_KEY, GEMINI_MODEL_NAME


def _build_prompt(context: str, question: str) -> str:
    """Construct a prompt for the LLM.

    Args:
        context: Concatenated text chunks retrieved from the vector store.
        question: The user's question to answer.

    Returns:
        A string containing the system instruction, context, and
        question formatted for Gemini.
    """
    system_instruction = (
        "You are a helpful assistant. Answer the question using only the\n"
        "information provided in the context. If the context is not\n"
        "sufficient to answer, say you don't know."
    )
    prompt = (
        f"{system_instruction}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    return prompt


async def generate_answer(
    question: str, context: str, *, temperature: float = 0.2
) -> str:
    """Generate an answer to a user's question based on provided context.

    Args:
        question: The question posed by the user.
        context: Supporting information retrieved from the vector store.
        temperature: Sampling temperature controlling randomness. Lower
        values produce more deterministic responses.

    Returns:
        The model's answer as a plain string.

    Raises:
        RuntimeError: If no API key is configured and no fallback is
        possible.

    Notes:
        If the Gemini client is
        unavailable or not configured, a fallback message is returned.
    """
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY env variable is not set - please set it for LLM interaction"
        )

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = _build_prompt(context, question)
    try:
        # * Generation config might be expanded to customize model's answer
        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                temperature=temperature,
            ),
        )
    except Exception as err:
        return f"[LLM error] Failed to generate response: {err}"
    finally:
        client.close()
    # Newer versions of the API return a 'text' attribute; older ones
    # return 'candidates' list. Check both for backwards compatibility.
    if hasattr(response, "text"):
        return response.text.strip()  # type: ignore[union-attr]
    if hasattr(response, "candidates") and response.candidates:
        return response.candidates[0].text.strip()  # type: ignore[attr-defined, no-any-return]
    return "[LLM error] Unexpected response format from the LLM."
