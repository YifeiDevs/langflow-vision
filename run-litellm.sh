#!/bin/bash
set -e

echo "API URL: http://localhost:4000/v1/chat/completions"

# Check for .venv
if [ ! -d ".venv" ]; then
    echo "Error: .venv not found. Please execute ./run-langflow-1.7.3.sh first."
    exit 1
fi

# Install litellm if not installed
if ! uv pip show litellm &> /dev/null; then
    echo "Installing litellm[proxy]..."
    uv pip install "litellm[proxy]"
fi

echo "Starting LiteLLMProxy..."
source .venv/bin/activate
litellm --config config.yaml