#!/bin/bash
set -e

# Install uv if not found
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source "$HOME/.local/bin/env"
fi

# Create virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating .venv..."
    uv venv --python 3.13.4
fi

# Install Langflow if not installed
if ! uv pip show langflow &> /dev/null; then
    echo "Installing Langflow and dependencies..."
    uv pip install langflow==1.7.3 apscheduler fastapi-sso python-multipart
fi

echo "Starting Langflow 1.7.3 -> http://localhost:7860"
export DO_NOT_TRACK=true
uv run langflow run