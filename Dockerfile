# Dockerfile for the RAG chatbot project.
#
# Builds a container image that runs the Chainlit application using Python 3.12.
# The image installs project dependencies and exposes port 8000 for the
# Chainlit web interface. The application entrypoint is defined via CMD.

FROM python:3.12-slim AS base

WORKDIR /app

# Install basic build dependencies and cleanup cache. The base image is slim
# so we install minimal extras needed for our dependencies (like git for
# sentence-transformers and curl for potential downloads).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Copy project metadata and source files. Include the lockfile so dependency
# resolution can reuse pinned versions when syncing.
COPY pyproject.toml .
COPY app app
COPY main.py main.py



# Install uv and project dependencies. We install a modern uv release via pip
# first, then synchronize the environment according to pyproject.toml. uv now
# manages a project-local virtualenv (/.venv) by default, and we rely on that
# environment instead of installing into the system interpreter.
RUN pip install --no-cache-dir uv \
    && uv sync

# Ensure the Chainlit entrypoint is on PATH by exposing uv's virtualenv bin
# directory created during sync.
ENV PATH="/app/.venv/bin:${PATH}"

# Expose the Chainlit port
EXPOSE 8000

# Default environment variables can be overridden at runtime. The Postgres
# credentials and API key must be provided via environment or .env file.
ENV PYTHONUNBUFFERED=1

# Run the Chainlit app on container start. The --headless flag prevents
# Chainlit from launching a local browser inside the container. Specify
# the module path to main.py relative to the working directory.
CMD ["chainlit", "run", "main.py", "--headless", "--host", "0.0.0.0", "--port", "8000"]
