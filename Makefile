## Makefile for RAG Chatbot Project
#
# This Makefile defines common development commands for linting, testing,
# building, and deploying the project. Docker and Docker Compose are
# required for container-based workflows (`make launch`). Tools such as
# `uv`, `ruff`, and `mypy` are only needed if you plan to run local
# development commands like `make check` or `make test`.

.PHONY: help check fix test build push launch delete

PROJECT_NAME := rag_chatbot
IMAGE_NAME ?= $(PROJECT_NAME):latest

## Show help for each make target
help:
	@echo "Available commands:"
	@echo "  make check     - Run linting (ruff) and type checking (mypy)"
	@echo "  make fix       - Automatically fix style issues with ruff"
	@echo "  make test      - Run the pytest test suite"
	@echo "  make build     - Build the Docker image"
	@echo "  make push      - Build and push the Docker image to a registry"
	@echo "  make launch    - Build and run the full stack with Docker Compose"
	@echo "  make delete    - Stop and remove the Docker Compose stack"

## Run code quality checks: ruff and mypy
check:
	@echo "Running ruff linter..."
	ruff check .
	@echo "Running mypy type checker..."
	mypy .

## Automatically fix import ordering and formatting issues using ruff
fix:
	@echo "Fixing code style issues with ruff..."
	ruff check --fix .

## Run the pytest test suite
test:
	@echo "Running tests..."
	pytest tests/unit/ -s -vv

## Build the Docker image for deployment
build:
	@echo "Building Docker image $(IMAGE_NAME)..."
	docker build -t $(IMAGE_NAME) .

## Push the Docker image to the configured registry
push: build
	@echo "Pushing Docker image $(IMAGE_NAME)..."
	docker push $(IMAGE_NAME)

## Build and run the full Docker Compose stack
launch:
	@if [ ! -f docker.env ]; then \
		echo "Error: docker.env not found. Copy .env.example to docker.env and set your secrets."; \
		exit 1; \
	fi
	@if ! grep -E "^GEMINI_API_KEY=.+" docker.env >/dev/null 2>&1; then \
		echo "Error: GEMINI_API_KEY is missing in docker.env. Set it before running 'make launch'."; \
		exit 1; \
	fi
	@echo "Launching application stack with Docker Compose..."
	docker compose --env-file docker.env up --build

## Stop and remove the Docker Compose stack
delete:
	@echo "Stopping and removing the Docker Compose stack..."
	docker compose down
