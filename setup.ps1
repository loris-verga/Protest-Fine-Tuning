# Creates the project's Python environment (.venv) with uv.
# Usage (PowerShell): powershell -ExecutionPolicy Bypass -File setup.ps1

# 1. Install uv (once per machine).
#    Uncomment the line if uv isn't installed, then open a new terminal.
# irm https://astral.sh/uv/install.ps1 | iex

# 2. Create .venv and install the exact versions from uv.lock.
uv sync

# 3. Done. To use the environment:
#    - run a command inside it: uv run python src/data_loading.py
#    - or activate it in your terminal: .venv\Scripts\Activate.ps1
