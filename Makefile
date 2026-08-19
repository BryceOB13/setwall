# Setwall — server-only targets:
#
#   make install    → sync the project environment
#   make dev        → sync with dev extras
#   make mcp        → start the MCP server on stdio (one local owner, no accounts)
#   make serve      → start it over HTTP: /mcp, /api/v1/*, /health (token accounts)
#   make lint       → ruff
#   make typecheck  → mypy
#   make test       → pytest
#   make clean      → remove caches and build output
#
# The environment is an in-tree .venv by default. If the checkout sits in a
# file-synced folder, keep it elsewhere: sync tools can set the macOS hidden
# flag on the editable install's .pth, and Python 3.13+ skips hidden .pth
# files, so the package silently fails to import. Override with
# `make UV_PROJECT_ENVIRONMENT=$$HOME/.venvs/setwall <target>`.
UV_PROJECT_ENVIRONMENT ?= .venv
export UV_PROJECT_ENVIRONMENT

.PHONY: install dev mcp run serve lint typecheck test clean doctor

install:
	@uv sync

dev:
	@uv sync --all-extras

mcp:
	@uv run setwall-mcp

run: mcp

serve:
	@SETWALL_TRANSPORT=streamable-http uv run setwall-mcp

lint:
	@uv run ruff check src/ tests/ integrations/

typecheck:
	@uv run mypy src/ --ignore-missing-imports

test:
	@uv run pytest -q

# Verify the server actually starts and the package imports — catches the
# hidden-.pth failure mode before you wire it into an MCP client.
doctor:
	@uv run python -c "import setwall as m; print('package OK:', m.__file__)"
	@uv run python -c "import sys; sys.path.insert(0,'src'); import setwall.server as s; import setwall.pipeline, setwall.edit, setwall.export_bundle, setwall.costs, setwall.sync, setwall.knowledge.craft_refs; print('tools registered:', len(s.mcp._tool_manager.list_tools()))"  # pipeline import matters: it registers the three flagship tools, exactly as __main__ does
	@echo "environment: $(UV_PROJECT_ENVIRONMENT)"

clean:
	@rm -rf __pycache__ */__pycache__ */*/__pycache__ \
	         .pytest_cache .ruff_cache .mypy_cache .hypothesis build dist *.egg-info
