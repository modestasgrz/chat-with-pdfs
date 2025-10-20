# RAG Chatbot Demo

This repository contains a Retrieval-Augmented Generation (RAG) chatbot built with Python, Chainlit for the user interface, PostgreSQL with PGVector for vector storage, and Google’s Gemini large language model. The project is designed as a lightweight showcase: it loads PDF documents into a temporary database, answers questions about their contents, and wipes all data at the end of each chat session.

## Features

*   **File upload & ingestion**: Users are prompted to upload PDF(s). The application extracts text using PyPDF2, splits it into overlapping chunks, embeds those chunks with a sentence transformer, and stores them in PostgreSQL using the PGVector extension.
*   **Semantic search**: When the user asks a question, the system embeds the query and performs a cosine-similarity search in the vector store to retrieve the most relevant chunks. Hybrid search (semantic + full-text) can be enabled with minor modifications (see comments in `vectorstore.py`).
*   **LLM integration**: Retrieved context is sent to Gemini via the `google-genai` SDK. The model generates an answer grounded in the document content. The current prompt is simple but documented for extension to more advanced strategies (few-shot examples, chain-of-thought, etc.).
*   **Chainlit UI**: The frontend and backend run in one process via Chainlit. The web interface supports file upload, displays a conversation transcript, and shows the sources used for each answer.
*   **Ephemeral sessions**: All document data is cleared when the chat ends.
*   **Dockerized deployment**: A `Dockerfile` and `docker-compose.yml` are provided to run the app and database locally or push to a cloud registry.
*   **Makefile & tooling**: `make launch` builds and runs the full Docker stack, while `make check`, `make test`, and `make fix` support local development workflows.

## Prerequisites

- Docker and Docker Compose (Docker Desktop or Docker Engine + compose plugin).
- GNU Make (usually pre-installed on macOS and Linux; install via `brew install make` on macOS if needed).
- Google Gemini API key with access to the `google-genai` SDK.
- Git for cloning the repository.

## Quick Start

1.  Clone the repository:
    ```bash
    git clone https://github.com/your-org/chat-with-pdfs.git
    cd chat-with-pdfs
    ```
2.  Prepare environment configuration:
    ```bash
    cp .env.example docker.env
    ```
    Edit `docker.env` and set `GEMINI_API_KEY=your-gemini-api-key` (plus any other overrides). If you plan to run the app outside Docker, also copy the file to `.env`:
    ```bash
    cp .env.example .env  # optional, for local Chainlit runs
    ```
    Docker Compose reads variables from `docker.env` when you invoke `make launch`; exporting `GEMINI_API_KEY` in your shell is not required. If you do export it, that value will take precedence over the one in `docker.env`.
3.  Build and start the application stack with Docker Compose:
    ```bash
    make launch
    ```
    This command builds the app image, reads configuration from `docker.env`, starts the Chainlit web UI on `http://localhost:8000`, and provisions PostgreSQL with the PGVector extension.
4.  Press `Ctrl+C` to stop the stack. To remove containers and networks afterwards, run:
    ```bash
    make delete
    ```
5.  (Optional) Run local tooling:
    ```bash
    make check  # lint + type check
    make test   # run tests
    ```

## Project Structure

```
├── app/
│   ├── __init__.py      # Package initialization
│   ├── config.py          # Config file
│   ├── main.py          # Chainlit app handlers
│   ├── ingest.py        # PDF parsing & chunking
│   ├── vectorstore.py   # PGVector database interface
│   └── llm.py           # Gemini API wrapper
├── tests/
│   ├── test_ingest.py
│   ├── test_vectorstore.py
│   └── test_llm.py
├── Dockerfile
├── docker-compose.yml
├── docker.env.example
├── Makefile
├── pyproject.toml
├── launch_manual.md
├── README.md
└── .env.example
```
