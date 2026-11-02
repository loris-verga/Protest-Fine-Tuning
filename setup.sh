#!/usr/bin/env bash
# Creates the project's Python environment (.venv) with uv.
# Usage: bash setup.sh

set -e  # stop the script at the first error

# 1. Install uv 
# curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create .venv and install the exact versions from uv.lock.
uv sync

# 3. To use the environment:
#    - run a command inside it: uv run python src/data_loading.py
#    - or activate it in your terminal: source .venv/bin/activate
