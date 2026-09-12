"""Entry point for running setwall-mcp as a module: python -m setwall."""

import logging
import os
import sys
from pathlib import Path


def _load_env_file() -> str | None:
    """Load a local ``.env`` into the environment, if one is findable.

    Real environment variables always win — an MCP client that passes keys
    via its own ``env`` block overrides whatever the file says. Returns the
    path loaded, or None.

    Searched, in order: ``$SETWALL_ENV_FILE``, the current working
    directory and its parents, then the repo root inferred from this file
    (covers clients that launch the server from an unrelated cwd).
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return None

    explicit = os.environ.get("SETWALL_ENV_FILE")
    candidates = [Path(explicit)] if explicit else []
    cwd = Path.cwd()
    candidates += [p / ".env" for p in (cwd, *cwd.parents)]
    # src/setwall/__main__.py -> repo root is three levels up.
    candidates.append(Path(__file__).resolve().parents[2] / ".env")

    for candidate in candidates:
        if candidate.is_file():
            load_dotenv(candidate, override=False)
            return str(candidate)
    return None


def main() -> None:
    """Start the setwall-mcp MCP server.

    Loads a local ``.env`` (without overriding real environment variables),
    configures logging to stderr only (required for stdio transport), then
    runs the FastMCP server with stdio transport.
    """
    env_path = _load_env_file()

    log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )
    # httpx INFO-logs every request URL — which is where query-string
    # credentials (api.data.gov keys) and signed provider result URLs live.
    # WARNING keeps transport errors visible.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logger = logging.getLogger(__name__)
    if env_path:
        logger.info("Loaded environment from %s", env_path)
    if not os.environ.get("DATABASE_PATH") or not os.environ.get("SETWALL_DATA_DIR"):
        logger.warning(
            "DATABASE_PATH/SETWALL_DATA_DIR not fully set — data will be "
            "written relative to the working directory (%s). Fine locally; a "
            "hosted deployment must point both at a mounted volume, because "
            "generated artifacts are the only copy of finished renders.",
            os.getcwd(),
        )

    # Imported after the .env load so module-level env reads see the values.
    from . import (  # noqa: F401  registers pipeline, edit, sound, agent, cost, export tools
        agents,
        costs,
        edit,
        export_bundle,
        pipeline,
        sound,
        sync,
        ui_operator,
    )
    from .knowledge import craft, craft_refs  # noqa: F401  craft corpus + reference tools
    from .server import mcp

    configured = [
        name
        for name, var in (
            ("Cohere embeddings", "COHERE_API_KEY"),
            ("fal generation", "FAL_KEY"),
            ("Claude Vision", "ANTHROPIC_API_KEY"),
            ("Nano Banana", "GEMINI_API_KEY"),
            ("Nano Banana", "GOOGLE_API_KEY"),
            ("Runway", "RUNWAYML_API_SECRET"),
            ("Runway", "RUNWAY_API_KEY"),
            ("Kling", "KLING_ACCESS_KEY"),
        )
        if os.environ.get(var)
    ]
    logger.info(
        "Capabilities with credentials: %s",
        ", ".join(dict.fromkeys(configured)) or "none",
    )
    if not os.environ.get("COHERE_API_KEY"):
        # The flagship path (index → select → generate) is dead without it,
        # and the failure otherwise surfaces only on the first tool call.
        logger.warning("COHERE_API_KEY is absent — index/select/generate will fail.")

    transport = os.environ.get("SETWALL_TRANSPORT", "stdio")
    if transport not in ("stdio", "sse", "streamable-http"):
        logger.warning("Unknown SETWALL_TRANSPORT %r; using stdio", transport)
        transport = "stdio"
    if transport == "stdio":
        mcp.run(transport="stdio")
        return
    # HTTP transports: the same app FastMCP would run, built here so CORS
    # wraps every route (server.build_http_app) — plugins in a browser
    # context need it; the MCP session manager's lifespan is untouched.
    import uvicorn

    from .server import build_http_app, cors_origins

    logger.info("HTTP transport %s; CORS origins %s", transport, ", ".join(cors_origins()))
    uvicorn.run(
        build_http_app(transport),
        host=mcp.settings.host,
        port=mcp.settings.port,
        log_level=mcp.settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
