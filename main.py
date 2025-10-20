"""Chainlit chat application for the RAG chatbot.

This module implements the Chainlit callbacks that orchestrate the
Retrieval-Augmented Generation (RAG) workflow. It prompts the user to
upload a PDF, processes the document into embeddings, stores them in
PostgreSQL via PGVector, and handles user questions by retrieving
relevant context and generating answers with Gemini.

Usage:
    Run the application with Chainlit:

        chainlit run app/main.py --headless --port 8000

    The web UI will prompt for a PDF file, then allow the user to ask
    questions about the document. Answers include excerpts of the
    supporting sources for transparency.

Note:
    Chainlit sessions are isolated. Uploaded documents and their
    embeddings are cleared when the user closes the chat, ensuring
    privacy and minimizing resource usage.
"""

import chainlit as cl
from loguru import logger

from app.config import TOP_K_DOCUMENTS
from app.ingest import process_pdf
from app.llm import generate_answer
from app.vectorstore import ScoredDocument, VectorStore


@cl.on_chat_start
async def on_chat_start() -> None:
    """Handle the start of a new chat session.

    When a user initiates a chat, prompt them to upload a PDF file. Once
    a file is received, process it to extract and chunk text, embed the
    chunks, and store them in the vector store. Provide feedback to the
    user during each step.
    """
    # Ask the user to upload one or more PDFs.
    files: list[cl.File] = await cl.AskFileMessage(  # type: ignore[assignment]
        content=(
            "Welcome! Please upload one or more PDF documents to begin. The "
            "chatbot will read the file(s) and answer questions based on their contents."
        ),
        accept=["application/pdf"],
        max_size_mb=20,
        max_files=5,
        timeout=180,
    ).send()
    if not files:
        await cl.Message(  # type: ignore[no-untyped-call]
            content="No file was uploaded. Please restart the chat to try again."
        ).send()
        return

    documents: list[str] = []
    succesful_pdfs: list[str] = []
    for file in files:
        processing_msg = cl.Message(content=f"Processing `{file.name}`...")
        await processing_msg.send()  # type: ignore[no-untyped-call]

        try:
            # Extract and chunk the PDF text
            chunks = await process_pdf(file)
            if not chunks:
                processing_msg.content = (
                    f"No text could be extracted from `{file.name}`. Continuing..."
                )
                await processing_msg.update()  # type: ignore[no-untyped-call]
                continue
            succesful_pdfs.append(file.name)
            documents.extend(chunks)

        except Exception as err:
            processing_msg.content = (
                f"An error occurred while processing `{file.name}`: {err}\n"
                "Please verify that the file is a valid PDF."
                "Continuing..."
            )
            await processing_msg.update()  # type: ignore[no-untyped-call]
            continue

    if not documents:
        processing_msg.content = (
            "No readable text was found in the uploaded file(s). Please upload a "
            "PDF that contains selectable text."
        )
        await processing_msg.update()  # type: ignore[no-untyped-call]
        return

    try:
        vector_store = VectorStore()
        logger.debug(f"Inserting {len(documents)} chunks")
        await vector_store.add_documents(documents)  # type: ignore[arg-type]
    except Exception as err:
        logger.exception("Failed to prepare document embeddings")
        processing_msg.content = (
            "Failed to prepare the document embeddings. Please try again later "
            f"or check the server logs for details: {err}"
        )
        await processing_msg.update()  # type: ignore[no-untyped-call]
        return

    # Save the vector store in the session for later queries
    cl.user_session.set("vector_store", vector_store)  # type: ignore[no-untyped-call]

    # Update message to indicate readiness for questions
    succesful_pdf_names_listed = ", ".join(
        [f"`{file_name}`" for file_name in succesful_pdfs]
    )
    processing_msg.content = f"Documents {succesful_pdf_names_listed} processed successfully! You can now ask your questions."
    await processing_msg.update()  # type: ignore[no-untyped-call]


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Handle a user's question during an active chat session.

    Retrieve the vector store from the session, perform a similarity
    search to obtain relevant text snippets, and generate an answer via
    the LLM. The response includes the answer and a list of source
    snippets used in generation.
    """
    vector_store: VectorStore | None = cl.user_session.get("vector_store")  # type: ignore[no-untyped-call]
    if vector_store is None:
        await cl.Message(  # type: ignore[no-untyped-call]
            content="No document is loaded. Please restart the chat and upload PDF(s)."
        ).send()
        return

    question = message.content.strip()
    if not question:
        await cl.Message(content="Please ask a non-empty question.").send()  # type: ignore[no-untyped-call]
        return

    thinking_msg = cl.Message(content="Searching for relevant context...")
    await thinking_msg.send()  # type: ignore[no-untyped-call]
    # Retrieve the most relevant chunks
    try:
        results: list[ScoredDocument] = await vector_store.query_similarity(
            question, top_k=TOP_K_DOCUMENTS
        )
        logger.debug(f"Num of results received: {len(results)}")
    except Exception as err:
        thinking_msg.content = (
            f"An error occurred during search: {err}. Please try again later."
        )
        await thinking_msg.update()  # type: ignore[no-untyped-call]
        return

    if not results:
        thinking_msg.content = (
            "I couldn't find any relevant information in the document."
        )
        await thinking_msg.update()  # type: ignore[no-untyped-call]
        return

    # Concatenate context for the LLM. They're joined with double newlines to
    # separate chunks clearly. In a more advanced system, they might be passed
    # as separate messages or the model can be instructed to cite them.
    context = "\n\n".join([r.content for r in results])

    # Generate answer using the LLM
    answer = await generate_answer(question, context)

    # Format the answer with source references. This includes a numbered list
    # of the snippets so the user can see which parts of the document
    # were used. Large chunks are truncated to 200 characters for
    # readability.
    source_lines = []
    for idx, item in enumerate(results, start=1):
        snippet: str = item.content
        preview = snippet[:200] + ("..." if len(snippet) > 200 else "")
        source_lines.append(f"[{idx}] {preview}")
    sources_formatted = "\n".join(source_lines)

    thinking_msg.content = f"{answer}\n\nSources:\n{sources_formatted}"
    await thinking_msg.update()  # type: ignore[no-untyped-call]


@cl.on_chat_end
def on_chat_end() -> None:
    """Clean up session-specific resources when the chat ends."""
    vector_store: VectorStore | None = cl.user_session.get("vector_store")  # type: ignore[no-untyped-call]
    if vector_store is not None:
        try:
            vector_store.clear()
        except Exception:
            pass
