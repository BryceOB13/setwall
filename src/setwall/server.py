"""FastMCP server instance, tool registration, and lifespan management.

Manages the Playwright browser, SQLite database, and language-model client
lifecycle via the FastMCP lifespan pattern. Registers the older text-based
MCP tools (owner-only), and the plain-HTTP routes that sit beside ``/mcp``
on an HTTP transport: ``/health``, account creation
(``POST /api/v1/accounts``), the Stripe webhook and the REST facade
``/api/v1/*``. The server serves no HTML: every route answers JSON or file
bytes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from mcp.server.fastmcp import Context, FastMCP
from playwright.async_api import async_playwright

from .database import (
    get_asset as db_get_asset,
)
from .database import (
    get_board_analysis as db_get_board_analysis,
)
from .database import (
    get_board_by_url,
    get_pins_by_board,
    get_unanalyzed_pins,
    get_workflow_run,
    init_db,
    list_all_boards,
    list_workflow_runs,
    search_pin_analyses,
    upsert_board,
    upsert_board_analysis,
    upsert_pin,
    upsert_pin_analysis,
)
from .database import (
    get_pin_analysis as db_get_pin_analysis,
)
from .database import (
    list_assets as db_list_assets,
)
from .exceptions import (
    DatabaseError,
    FormatterError,
    GenerationError,
    ScraperError,
    SetwallError,
    VisionAnalysisError,
    WorkflowError,
)
from .formatters import FORMATTERS
from .formatters import chatgpt as _chatgpt  # noqa: F401
from .formatters import comfyui as _comfyui  # noqa: F401
from .formatters import kling as _kling  # noqa: F401
from .formatters import midjourney as _midjourney  # noqa: F401
from .formatters import nano_banana as _nano_banana  # noqa: F401
from .formatters import openai_images as _openai_images  # noqa: F401
from .formatters import runway as _runway  # noqa: F401
from .generation import AssetStore, KlingClient, NanoBananaClient, RunwayClient
from .matching import rank_pins_by_query
from .models import (
    AnalysisStatus,
    AssetKind,
    BoardAnalysis,
    ImageAnalysis,
    Pin,
    PinAnalysis,
    TargetModel,
)
from .prompt_intellect import (
    PromptBrief,
    festival_recipe_establishing,
    festival_recipe_performance_close,
    festival_recipe_portrait_intro,
    synthesize_cinematic_prompt,
)
from .scraper import download_image, resolve_image_url, scrape_board
from .vision import analyze_board_images, compute_board_analysis
from .workflows import available_presets, run_preset

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = logging.getLogger(__name__)


# ─── Lifespan ───


@asynccontextmanager
async def lifespan(server: FastMCP) -> AsyncIterator[dict[str, Any]]:
    """Manage shared resources: Playwright browser, SQLite DB, Anthropic client.

    Launches a headless Chromium browser, initializes the
    SQLite database, and creates an Anthropic client. All three are yielded
    as a dict and cleaned up on shutdown.

    Args:
        server: The FastMCP server instance.

    Yields:
        Dict with ``browser``, ``db``, and ``anthropic_client`` keys.
    """
    # The browser is a FALLBACK — ingest is HTTP-first — so a machine without
    # installed browsers must degrade to HTTP-only ingest, not fail to start.
    # A container that never runs `playwright install` still serves every tool
    # except the browser-path scrape.
    playwright = None
    browser = None
    headless = os.environ.get("SCRAPER_HEADLESS", "true").lower() in ("true", "1", "yes")
    try:
        playwright = await async_playwright().start()
        browser = await playwright.chromium.launch(
            headless=headless,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
            ],
        )
        logger.info("Playwright browser launched (headless=%s)", headless)
    except Exception as exc:
        logger.warning(
            "Playwright browser unavailable (%s) — HTTP-first ingest still works; "
            "the browser-fallback scrape will error per-call. Install with: "
            "uv run playwright install chromium",
            str(exc)[:200],
        )

    db = await init_db()
    logger.info("Database initialized")

    # Serve-time logging tables must exist before the first selection is
    # served, because the serve is what writes to them. Imported here rather
    # than at module top to keep server importable without the selection stack.
    from .selection import propensity as _propensity

    await _propensity.init_schema(db)
    logger.info("Propensity log schema ready")

    client = default_llm_client()
    logger.info(
        "LLM client: %s",
        client.credential.label if client is not None else "none configured (env)",
    )

    from .identity import AccountStore

    accounts = AccountStore()
    logger.info(
        "Account store %s",
        "configured (Supabase)" if accounts.configured else
        "not configured — local owner mode only",
    )

    state = {"browser": browser, "db": db, "anthropic_client": client,
             "accounts": accounts}
    HTTP_STATE.clear()
    HTTP_STATE.update(state)
    try:
        yield state
    finally:
        if browser is not None:
            await browser.close()
            logger.info("Playwright browser closed")
        await db.close()
        logger.info("Database connection closed")
        if playwright is not None:
            await playwright.stop()
            logger.info("Playwright stopped")


# Host/port only matter on the HTTP transport (stdio ignores them). Defaults
# stay localhost-locked; a hosted deployment sets HOST/PORT explicitly and
# fronts them with its own TLS/auth.
mcp = FastMCP(
    "setwall",
    lifespan=lifespan,
    host=os.environ.get("HOST", "127.0.0.1"),
    port=int(os.environ.get("PORT", "8000")),
)


def cors_origins() -> list[str]:
    """``SETWALL_CORS_ORIGINS``: comma-separated origins, default ``*``."""
    raw = os.environ.get("SETWALL_CORS_ORIGINS", "*")
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or ["*"]


def build_http_app(transport: str = "streamable-http") -> Any:
    """The Starlette app for an HTTP transport, with CORS on every route.

    FastMCP builds this app inside ``mcp.run()`` with no middleware hook, so
    ``__main__`` builds it here and runs uvicorn itself. Browser-hosted
    clients (a Premiere UXP panel, ComfyUI's web frontend) cannot call
    ``/api/v1/*`` or ``/mcp`` cross-origin without it.
    ``allow_headers=["*"]`` because ``X-LLM-*`` is a header family CORS
    cannot prefix-match; credentials are only allowed with explicit origins
    (browsers reject ``*`` + credentials, and a Bearer header set by script
    is not a credential in CORS terms).
    """
    from starlette.middleware.cors import CORSMiddleware

    app = mcp.sse_app() if transport == "sse" else mcp.streamable_http_app()
    # The board-sync scheduler rides the Starlette lifespan (which runs at app
    # boot), not the FastMCP one (which runs at the first MCP session): a
    # REST-only deployment must still get its scheduler. stdio never does.
    inner_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def _with_scheduler(app_: Any) -> Any:
        async with inner_lifespan(app_):
            await _ensure_http_state()
            from . import sync as _sync

            _sync.start_scheduler(lambda: HTTP_STATE)
            try:
                yield
            finally:
                await _sync.stop_scheduler()

    app.router.lifespan_context = _with_scheduler
    origins = cors_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST", "HEAD", "OPTIONS", "DELETE"],
        allow_headers=["*"],
        expose_headers=[
            "Mcp-Session-Id", "Content-Length", "Content-Type", "Content-Disposition", "ETag",
        ],
        allow_credentials=origins != ["*"],
        max_age=600,
    )
    return app


DEFAULT_SOURCE_URL = "https://github.com/BryceOB13/setwall"
SOURCE_LICENSE = "AGPL-3.0-only"


def source_url() -> str:
    """Where this deployment's source is published.

    ``SETWALL_SOURCE_URL`` lets an operator running a modified copy point at
    their own source (AGPL-3.0, section 13); only an http(s) URL is accepted.
    """
    url = os.environ.get("SETWALL_SOURCE_URL", "").strip()
    return url if url.startswith(("https://", "http://")) else DEFAULT_SOURCE_URL


@mcp.custom_route("/health", methods=["GET"])
async def _health(request):  # type: ignore[no-untyped-def]
    """Liveness probe for a load balancer; only exists on the HTTP transport.

    Also the server's source offer: the reply names where this deployment's
    source is published and the licence it is under.
    """
    from starlette.responses import JSONResponse

    return JSONResponse({
        "status": "ok",
        "service": "setwall",
        "source": source_url(),
        "license": SOURCE_LICENSE,
    })


@mcp.custom_route("/stripe/webhook", methods=["POST"])
async def _stripe_webhook(request):  # type: ignore[no-untyped-def]
    """Stripe events → entitlements. The only writer of tier changes.

    Answers 404 unless STRIPE_WEBHOOK_SECRET is set: billing is optional and
    a server without it has no webhook. Signature-verified against that
    secret; an unverified or unparseable event gets a 400, and a store
    failure a 500 so Stripe redelivers (at-least-once delivery plus the
    idempotency key on the ledger is the durability story).
    """
    from starlette.responses import JSONResponse

    from .billing import process_webhook
    from .exceptions import SetwallError
    from .identity import AccountStore

    if not os.environ.get("STRIPE_WEBHOOK_SECRET", "").strip():
        return JSONResponse({"error": "billing is not configured"}, status_code=404)
    payload = await request.body()
    try:
        result = await process_webhook(
            payload, request.headers.get("stripe-signature", ""), AccountStore()
        )
    except SetwallError as exc:
        if "SIGNATURE_INVALID" in str(exc):
            logger.warning("Stripe webhook rejected: bad signature")
            return JSONResponse({"error": "invalid signature"}, status_code=400)
        # Store/transient failure: 500 so Stripe redelivers. Grants are
        # idempotent (ledger-first RPC), so redelivery cannot double-apply.
        logger.warning("Stripe webhook processing failed: %s", exc)
        return JSONResponse({"error": "processing failed"}, status_code=500)
    return JSONResponse({"received": True, "result": result})


# Shared lifespan state for the plain-HTTP surface. The REST facade and
# account creation are starlette routes without an MCP Context, so the lifespan
# publishes its resources here and _http_ctx() wraps them in a stub Context —
# every REST call then runs the EXACT tool implementation, same auth path,
# same quotas, zero duplicated logic.
HTTP_STATE: dict[str, Any] = {}

# FastMCP enters the lifespan when the first MCP session starts, not when the
# HTTP app boots, so a REST request can arrive before the lifespan has run.
# The REST facade therefore initializes its own state lazily on first use,
# guarded by a lock so concurrent first requests build it once. The lifespan,
# when it does run, overwrites with its richer state (browser included).
_HTTP_STATE_LOCK: asyncio.Lock | None = None


async def _ensure_http_state() -> None:
    global _HTTP_STATE_LOCK
    if "accounts" in HTTP_STATE and "db" in HTTP_STATE:
        return

    if _HTTP_STATE_LOCK is None:
        _HTTP_STATE_LOCK = asyncio.Lock()
    async with _HTTP_STATE_LOCK:
        if "accounts" in HTTP_STATE and "db" in HTTP_STATE:
            return
        from .database import init_db
        from .identity import AccountStore
        from .selection import propensity as _propensity

        db = await init_db()
        await _propensity.init_schema(db)
        HTTP_STATE.setdefault("browser", None)
        HTTP_STATE["db"] = db
        HTTP_STATE["anthropic_client"] = default_llm_client()
        HTTP_STATE["accounts"] = AccountStore()
        logger.info("HTTP_STATE lazily initialized for the REST facade")


def _http_ctx(request: Any) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        request_context=SimpleNamespace(lifespan_context=HTTP_STATE, request=request)
    )


@mcp.custom_route("/api/v1/accounts", methods=["POST"])
async def _create_account_http(request):  # type: ignore[no-untyped-def]
    """Self-serve account creation: email in, token out, returned exactly once.

    Unauthenticated and JSON only. The account always opens on the free
    tier: naming a paid tier adds a Checkout link to the reply when billing
    is configured, and the tier moves when the Stripe webhook records the
    payment. Validation and the store check run before the rate limiter, so
    a malformed request or an unconfigured server does not consume an
    attempt. The limit is keyed on ``provisioning.client_address``: the
    socket peer unless a trusted proxy is configured. The operator route
    below and the owner-only ``create_account`` MCP tool are the other ways
    in; all three call ``AccountStore.create_account``.

    Replies: 200 created, 400 malformed, 409 the email already has an
    account, 429 over a limit, 503 the store is not configured or did not
    answer.
    """
    from starlette.responses import JSONResponse

    from . import billing
    from .exceptions import SetwallError
    from .identity import AccountExistsError, AccountStore
    from .provisioning import (
        ERRORS,
        TIERS,
        billing_configured,
        client_address,
        creation_allowed,
        mcp_config,
        mcp_url_for,
    )

    ip = client_address(request)
    mcp_url = mcp_url_for(request)

    try:
        parsed = await request.json()
    except Exception:
        return JSONResponse({"error": ERRORS["not_json"]}, status_code=400)
    body: dict[str, Any] = parsed if isinstance(parsed, dict) else {}
    email = str(body.get("email", "")).strip().lower()
    tier = str(body.get("tier") or "free").strip().lower()

    def refuse(message: str, status: int):  # type: ignore[no-untyped-def]
        return JSONResponse({"error": message}, status_code=status)

    if "@" not in email or len(email) > 200:
        return refuse(ERRORS["bad_email"], 400)
    if tier not in TIERS:
        return refuse(ERRORS["bad_tier"], 400)
    store = AccountStore()
    if not store.configured:
        return refuse(ERRORS["closed"], 503)
    if not creation_allowed(ip):
        return refuse(ERRORS["rate"], 429)
    try:
        account, token = await store.create_account(email, "free")
    except AccountExistsError:
        return refuse(ERRORS["duplicate"], 409)
    except SetwallError as exc:
        logger.warning("account creation failed for %s: %s", ip, str(exc)[:200])
        return refuse(ERRORS["unavailable"], 503)

    checkout_url: str | None = None
    if tier != "free" and billing_configured():
        try:
            checkout_url = await billing.checkout_url(
                account.id, email, f"setwall_{tier}_monthly"
            )
        except Exception as exc:
            # The token is already minted; a Checkout failure must not lose it.
            logger.warning(
                "account creation: checkout link for %s failed: %s", tier, str(exc)[:200]
            )
            checkout_url = None

    logger.info("account created: %s (account %s, asked for %s)", email, account.id, tier)
    return JSONResponse(
        {
            "account_id": account.id,
            "email": email,
            "tier": "free",
            "requested_tier": tier,
            "api_token": token,
            "mcp_url": mcp_url,
            "config": mcp_config(mcp_url, token),
            "checkout_url": checkout_url,
        },
        headers={"Cache-Control": "no-store"},
    )


@mcp.custom_route("/api/v1/admin/accounts", methods=["POST"])
async def _admin_create_accounts(request):  # type: ignore[no-untyped-def]
    """Operator provisioning: create up to ``MAX_BATCH`` accounts in one call.

    Exists only when ``SETWALL_ADMIN_TOKEN`` is set (404 otherwise) and
    takes that token as its bearer (401 otherwise). It is not an account
    token and opens no other route. The public creation limiter does not
    apply. Each entry names an email and, optionally, a tier; any tier in
    ``identity.TIER_CAPS`` is accepted.

    The reply is 200 with one result per entry, in order: ``created`` (with
    the account id and the token, shown once), ``exists`` (that email has an
    account, so a repeated request does not duplicate), ``invalid`` or
    ``failed``. Accounts are created one at a time; a failure part-way
    leaves the earlier ones in place and reports the rest individually.
    """
    from starlette.responses import JSONResponse

    from .exceptions import SetwallError
    from .identity import TIER_CAPS, AccountExistsError, AccountStore
    from .provisioning import ERRORS, MAX_BATCH, admin_enabled, admin_token_ok

    def refuse(message: str, status: int):  # type: ignore[no-untyped-def]
        return JSONResponse({"error": message}, status_code=status)

    if not admin_enabled():
        return refuse(ERRORS["admin_off"], 404)
    if not admin_token_ok(request.headers.get("authorization", "")):
        return refuse(ERRORS["admin_auth"], 401)
    try:
        parsed = await request.json()
    except Exception:
        return refuse(ERRORS["admin_body"], 400)
    entries = parsed.get("accounts") if isinstance(parsed, dict) else None
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_BATCH:
        return refuse(ERRORS["admin_body"], 400)
    store = AccountStore()
    if not store.configured:
        return refuse(ERRORS["closed"], 503)

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in entries:
        item: dict[str, Any] = entry if isinstance(entry, dict) else {}
        email = str(item.get("email", "")).strip().lower()
        tier = str(item.get("tier") or "free").strip().lower()
        if "@" not in email or len(email) > 200:
            results.append({"email": email, "status": "invalid", "error": ERRORS["bad_email"]})
            continue
        if tier not in TIER_CAPS:
            results.append({
                "email": email, "status": "invalid",
                "error": f"Unknown tier. Tiers: {', '.join(TIER_CAPS)}.",
            })
            continue
        if email in seen:
            results.append({"email": email, "status": "exists"})
            continue
        seen.add(email)
        try:
            account, token = await store.create_account(email, tier)
        except AccountExistsError:
            results.append({"email": email, "status": "exists"})
        except SetwallError as exc:
            logger.warning("operator provisioning failed for one entry: %s", str(exc)[:200])
            results.append({"email": email, "status": "failed", "error": ERRORS["unavailable"]})
        else:
            results.append({
                "email": email, "status": "created", "account_id": account.id,
                "tier": account.tier, "api_token": token,
            })
    created = sum(1 for r in results if r["status"] == "created")
    logger.info("operator provisioning: %d of %d created", created, len(results))
    return JSONResponse(
        {"created": created, "results": results},
        headers={"Cache-Control": "no-store"},
    )


# ── REST facade: the integration surface for UI tools ────────────────────
# Any tool that can POST JSON with a Bearer header can pull ranked references
# out of a board and push finished frames/videos back in — ComfyUI nodes,
# editing-suite plugins. Same implementations, same auth,
# same quotas as the MCP tools: the stub ctx routes straight into them.


@mcp.custom_route("/api/v1/select", methods=["POST"])
async def _api_select(request):  # type: ignore[no-untyped-def]
    await _ensure_http_state()
    from starlette.responses import JSONResponse

    from . import pipeline

    body = await request.json()
    result = await pipeline.select_references(
        board_url=body.get("board_url", ""),
        scene=body.get("scene", ""),
        target_model=body.get("target_model", "fal/seedance_2_5_ref2v"),
        k=body.get("k"),
        diversity=float(body.get("diversity", 0.7)),
        order=body.get("order", "relevance"),
        curate=bool(body.get("curate", False)),
        ctx=_http_ctx(request),
    )
    return JSONResponse(result, status_code=_rest_status(result))


@mcp.custom_route("/api/v1/index", methods=["POST"])
async def _api_index(request):  # type: ignore[no-untyped-def]
    await _ensure_http_state()
    from starlette.responses import JSONResponse

    from . import pipeline

    body = await request.json()
    result = await pipeline.index_board(
        board_url=body.get("board_url", ""),
        max_pins=int(body.get("max_pins", 50)),
        ctx=_http_ctx(request),
    )
    return JSONResponse(result, status_code=_rest_status(result))


@mcp.custom_route("/api/v1/keep", methods=["POST"])
async def _api_keep(request):  # type: ignore[no-untyped-def]
    """The feedback half: a UI tool posts the render it liked; Setwall stores
    it as shot-aware keyframes that rank in the next selection."""
    await _ensure_http_state()
    from starlette.responses import JSONResponse

    from . import pipeline

    body = await request.json()
    result = await pipeline.keep_generation(
        video=body.get("video", ""),
        board_url=body.get("board_url", ""),
        title=body.get("title"),
        max_frames=int(body.get("max_frames", 8)),
        keep_video=bool(body.get("keep_video", True)),
        ctx=_http_ctx(request),
    )
    return JSONResponse(result, status_code=_rest_status(result))


@mcp.custom_route("/api/v1/account", methods=["GET"])
async def _api_account(request):  # type: ignore[no-untyped-def]
    await _ensure_http_state()
    from starlette.responses import JSONResponse

    from . import pipeline

    result = await pipeline.account_status(ctx=_http_ctx(request))
    return JSONResponse(result, status_code=_rest_status(result))


def _rest_status(result: dict[str, Any]) -> int:
    """HTTP status for a tool answer: 401 for a missing or unknown token,
    400 for any other tool error, 200 otherwise."""
    if not result.get("error"):
        return 200
    return 401 if result.get("error_type") == "AuthRequiredError" else 400


async def _rest_account(request: Any) -> tuple[Any, Any]:
    """``(account, None)`` or ``(None, 401 JSONResponse)`` for a byte route."""
    from starlette.responses import JSONResponse

    try:
        return await resolve_cached(_http_ctx(request)), None
    except SetwallError as exc:
        return None, JSONResponse(_error_response(exc), status_code=401)


def _not_found(what: str) -> Any:
    from starlette.responses import JSONResponse

    # A foreign row answers exactly like a missing one: no enumeration.
    return JSONResponse({"error": True, "message": f"No such {what}."}, status_code=404)


async def _json_body(request: Any) -> dict[str, Any]:
    try:
        body = await request.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _with_asset_urls(request: Any, result: dict[str, Any]) -> dict[str, Any]:
    """Decorate a tool answer's ``assets`` / ``files`` rows with fetchable URLs."""
    from . import serving

    base = serving.public_base(request)
    if not base or result.get("error"):
        return result
    for row in result.get("assets") or []:
        if row.get("id") is not None:
            row["url"] = serving.asset_url(base, int(row["id"]))
    return result


@mcp.custom_route("/api/v1/export", methods=["POST"])
async def _api_export(request):  # type: ignore[no-untyped-def]
    """The ordered export bundle (export_selection): ranked files + sheet +
    cheatsheet, each with a URL a plugin can fetch."""
    await _ensure_http_state()
    from starlette.responses import JSONResponse

    from . import export_bundle

    body = await _json_body(request)
    roles = body.get("roles")
    result = await export_bundle.export_selection(
        board_url=body.get("board_url", ""),
        scene=body.get("scene", ""),
        target_model=body.get("target_model", "fal/seedance_2_5_ref2v"),
        k=body.get("k"),
        diversity=float(body.get("diversity", 0.7)),
        order=body.get("order", "relevance"),
        roles=[str(r) for r in roles] if isinstance(roles, list) else None,
        destination=body.get("destination", "export_bundle"),
        out_dir=body.get("out_dir"),
        curate=bool(body.get("curate", False)),
        ctx=_http_ctx(request),
    )
    return JSONResponse(result, status_code=_rest_status(result))


@mcp.custom_route("/api/v1/edits", methods=["GET", "POST"])
async def _api_edits(request):  # type: ignore[no-untyped-def]
    """GET: your edits. POST: start one from an https video URL (create_edit)."""
    await _ensure_http_state()
    from starlette.responses import JSONResponse

    from . import edit

    if request.method == "GET":
        result = await edit.list_edits_tool(ctx=_http_ctx(request))
    else:
        body = await _json_body(request)
        result = await edit.create_edit(
            source=str(body.get("source", "")),
            name=body.get("name"),
            board_url=body.get("board_url"),
            detect=bool(body.get("detect", True)),
            cut_threshold=float(body.get("cut_threshold", 0.30)),
            ctx=_http_ctx(request),
        )
    return JSONResponse(result, status_code=_rest_status(result))


@mcp.custom_route("/api/v1/edits/{edit_id:int}", methods=["GET"])
async def _api_edit_status(request):  # type: ignore[no-untyped-def]
    await _ensure_http_state()
    from starlette.responses import JSONResponse

    from . import edit

    result = await edit.edit_status(int(request.path_params["edit_id"]), ctx=_http_ctx(request))
    return JSONResponse(result, status_code=_rest_status(result))


@mcp.custom_route("/api/v1/edits/{edit_id:int}/export", methods=["POST"])
async def _api_edit_export(request):  # type: ignore[no-untyped-def]
    """Assemble the edit; the answer carries the MP4 and the .otio/.edl
    sidecars as assets with URLs."""
    await _ensure_http_state()
    from starlette.responses import JSONResponse

    from . import edit

    body = await _json_body(request)
    result = await edit.export_edit_tool(
        int(request.path_params["edit_id"]),
        out_path=body.get("out_path"),
        timeline=bool(body.get("timeline", True)),
        include_cuts=bool(body.get("include_cuts", False)),
        ctx=_http_ctx(request),
    )
    return JSONResponse(_with_asset_urls(request, result),
                        status_code=_rest_status(result))


@mcp.custom_route("/api/v1/boards/sync", methods=["GET", "POST"])
async def _api_boards_sync(request):  # type: ignore[no-untyped-def]
    """POST: reconcile a board with its source (sync_board). GET: recent
    sync runs and the scheduler's state (sync_status)."""
    await _ensure_http_state()
    from starlette.responses import JSONResponse

    from . import sync as _sync

    _account, denied = await _rest_account(request)
    if denied is not None:
        return denied
    if request.method == "GET":
        board_url = request.query_params.get("board_url") or None
        result = await _sync.sync_status(board_url=board_url, ctx=_http_ctx(request))
    else:
        body = await _json_body(request)
        max_pins = body.get("max_pins")
        result = await _sync.sync_board(
            board_url=str(body.get("board_url", "")),
            force=bool(body.get("force", False)),
            max_pins=int(max_pins) if max_pins is not None else None,
            ctx=_http_ctx(request),
        )
    return JSONResponse(result, status_code=_rest_status(result))


@mcp.custom_route("/api/v1/generate", methods=["POST"])
async def _api_generate(request):  # type: ignore[no-untyped-def]
    """generate_video over REST: select from the board, render on the
    account's stored fal/Runway key (store one with POST /api/v1/provider_keys).
    ``dry_run`` reports what would be sent without spending."""
    await _ensure_http_state()
    from starlette.responses import JSONResponse

    from . import pipeline

    body = await _json_body(request)
    duration = body.get("duration_s")
    seed = body.get("seed")
    result = await pipeline.generate_video(
        board_url=str(body.get("board_url", "")),
        scene=str(body.get("scene", "")),
        model=str(body.get("model", "fal/seedance_2_5_ref2v")),
        source_video=body.get("source_video") or None,
        duration_s=float(duration) if duration is not None else None,
        aspect=body.get("aspect") or None,
        diversity=float(body.get("diversity", 0.7)),
        order=str(body.get("order", "relevance")),
        seed=int(seed) if seed is not None else None,
        dry_run=bool(body.get("dry_run", False)),
        ctx=_http_ctx(request),
    )
    return JSONResponse(result, status_code=_rest_status(result))


@mcp.custom_route("/api/v1/provider_keys", methods=["POST"])
async def _api_provider_keys(request):  # type: ignore[no-untyped-def]
    """store_provider_key over REST, so a plugin user never needs an MCP
    client to bring their own fal / Runway / ElevenLabs / LLM key."""
    await _ensure_http_state()
    from starlette.responses import JSONResponse

    from . import pipeline

    body = await _json_body(request)
    result = await pipeline.store_provider_key(
        provider=str(body.get("provider", "")),
        api_key=str(body.get("api_key", "")),
        model=body.get("model") or None,
        base_url=body.get("base_url") or None,
        make_default=bool(body.get("make_default", True)),
        ctx=_http_ctx(request),
    )
    return JSONResponse(result, status_code=_rest_status(result))


UPLOAD_EXTENSIONS = frozenset({".mp4", ".mov", ".webm", ".mkv", ".m4v", ".png", ".jpg", ".jpeg",
                               ".webp", ".zip"})  # .zip: a platform export for index_source


@mcp.custom_route("/api/v1/upload", methods=["POST"])
async def _api_upload(request):  # type: ignore[no-untyped-def]
    """Raw-body upload for renders a plugin holds as bytes (ComfyUI output,
    an NLE export): ``Content-Type`` + ``X-Filename`` headers, body = the
    file. Lands under the artifacts root as an ``upload`` asset the account
    owns; feed its ``path`` to /api/v1/keep or its ``url`` anywhere."""
    await _ensure_http_state()
    import hashlib
    import mimetypes as _mt

    from starlette.responses import JSONResponse

    from . import serving
    from .database import insert_asset
    from .generation.asset_store import _generated_root

    account, denied = await _rest_account(request)
    if denied is not None:
        return denied
    filename = os.path.basename(request.headers.get("x-filename", "upload.bin"))
    ext = os.path.splitext(filename)[1].lower()
    if ext not in UPLOAD_EXTENSIONS:
        return JSONResponse(
            {"error": True, "message": f"Extension {ext or '(none)'} is not accepted; send one of "
             + ", ".join(sorted(UPLOAD_EXTENSIONS)) + " in X-Filename."},
            status_code=400,
        )
    cap = int(os.environ.get("SETWALL_MAX_VIDEO_MB", "512")) * 1024 * 1024
    digest = hashlib.sha256()
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > cap:
            return JSONResponse(
                {"error": True, "message": f"Upload exceeds {cap // (1024 * 1024)} MB "
                 "(SETWALL_MAX_VIDEO_MB)."},
                status_code=413,
            )
        digest.update(chunk)
        chunks.append(chunk)
    if total == 0:
        return JSONResponse({"error": True, "message": "Empty upload."}, status_code=400)
    sha = digest.hexdigest()
    target_dir = _generated_root() / "uploads" / account.id
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{sha}{ext}"
    deduplicated = target.exists()
    if not deduplicated:
        target.write_bytes(b"".join(chunks))
    mime = request.headers.get("content-type") or _mt.guess_type(filename)[0]
    asset_id = await insert_asset(
        HTTP_STATE["db"], kind="upload", local_path=str(target), mime_type=mime,
        owner_id=account.id,
        metadata_json=json.dumps({"filename": filename, "sha256": sha, "bytes": total}),
    )
    base = serving.public_base(request)
    return JSONResponse({
        "asset_id": asset_id, "path": str(target), "bytes": total, "sha256": sha,
        "deduplicated": deduplicated, "url": serving.asset_url(base, asset_id) if base else None,
    })


@mcp.custom_route("/api/v1/assets/{asset_id:int}", methods=["GET", "HEAD"])
async def _api_asset_bytes(request):  # type: ignore[no-untyped-def]
    """The bytes of an artifact this account owns (bundle files, exports,
    uploads, sounds, kept videos). Content-Type, Content-Length, ETag; HEAD
    answered; never a redirect (serving.py)."""
    await _ensure_http_state()
    from starlette.responses import JSONResponse

    from . import serving

    account, denied = await _rest_account(request)
    if denied is not None:
        return denied
    row = await db_get_asset(HTTP_STATE["db"], int(request.path_params["asset_id"]))
    if row is None or not serving.asset_visible(row, account):
        return _not_found("asset")
    if not row.get("local_path"):
        return JSONResponse(
            {"error": True, "message": "This asset is a generation ledger row; its bytes "
             "were never downloaded. keep_generation persists a render."},
            status_code=410,
        )
    if not serving.path_is_served(row["local_path"], is_owner=account.is_owner):
        return _not_found("asset")
    return serving.file_response(row["local_path"], row.get("mime_type"))


@mcp.custom_route("/api/v1/images/{content_hash}", methods=["GET", "HEAD"])
async def _api_image_bytes(request):  # type: ignore[no-untyped-def]
    """The exact pixels a board indexed under this content hash — what a
    selection's ``content_hash`` points at — for boards this account owns."""
    await _ensure_http_state()
    from . import serving

    account, denied = await _rest_account(request)
    if denied is not None:
        return denied
    content_hash = str(request.path_params.get("content_hash", "")).lower()
    if not serving.IMAGE_HASH_RE.match(content_hash):
        return _not_found("image")
    rows = await serving.image_rows(HTTP_STATE["db"], content_hash)
    row = serving.visible_image(rows, account)
    if row is None or not serving.path_is_served(
        row.get("local_image_path"), is_owner=account.is_owner
    ):
        return _not_found("image")
    return serving.file_response(row["local_image_path"], row.get("mime_type"))


def account_from_ctx(ctx: Any) -> Any:
    """Resolve the calling account for one tool invocation.

    stdio has no request and is the machine's owner. The HTTP transport
    carries ``Authorization: Bearer sw_...``; resolution hits a small
    process-level cache so the hot path costs a dict lookup, not a Supabase
    round trip per call.
    """
    from .identity import _LOCAL_OWNER

    request = getattr(getattr(ctx, "request_context", None), "request", None)
    if request is None:
        # Only genuinely-local stdio may fall through to the owner. On the
        # HTTP transport a missing request object is a transport anomaly, and
        # anomalies must not mint the unmetered all-seeing account.
        if os.environ.get("SETWALL_TRANSPORT", "stdio") != "stdio":
            from .exceptions import SetwallError

            raise SetwallError(
                "Authentication required: no request context on the HTTP transport."
            )
        return _LOCAL_OWNER
    auth = request.headers.get("authorization", "")
    token = auth.removeprefix("Bearer ").strip() if auth.lower().startswith("bearer ") else ""
    if not token:
        from .exceptions import AuthRequiredError

        raise AuthRequiredError(
            "This Setwall server requires an API token: Authorization: Bearer sw_..."
        )
    return token  # resolved async by the caller via resolve_cached


_ACCOUNT_CACHE: dict[str, tuple[Any, float]] = {}
_ACCOUNT_CACHE_TTL_S = 300.0
_ACCOUNT_CACHE_MAX = 512


async def resolve_cached(ctx: Any) -> Any:
    """The async half of account resolution, with a TTL'd token-hash cache.

    Keyed by SHA-256 of the token, so distinct tokens can never collide. The
    TTL bounds staleness: an account row removed in the database stops
    resolving within five minutes, and stored provider keys are re-read
    without a restart. The cache holds 512 accounts; when it is full the oldest
    entry is dropped.
    """
    import time as _time

    from .identity import AccountStore, hash_token, resolve_account

    maybe = account_from_ctx(ctx)
    if not isinstance(maybe, str):
        return maybe  # the local owner
    cache_key = hash_token(maybe)
    hit = _ACCOUNT_CACHE.get(cache_key)
    if hit is not None and _time.monotonic() - hit[1] < _ACCOUNT_CACHE_TTL_S:
        return hit[0]
    account = await resolve_account(maybe, AccountStore())
    _ACCOUNT_CACHE.pop(cache_key, None)
    while len(_ACCOUNT_CACHE) >= _ACCOUNT_CACHE_MAX:
        # Oldest insertion first: a full cache costs one entry, not all of them.
        _ACCOUNT_CACHE.pop(next(iter(_ACCOUNT_CACHE)))
    _ACCOUNT_CACHE[cache_key] = (account, _time.monotonic())
    return account


def default_llm_client() -> Any:
    """The server's own model from the environment, or ``None``.

    Kept under the historical ``anthropic_client`` state key: it is an
    ``LLMClient`` now, Anthropic-shaped on every vendor, so the vision,
    curation and moodboard code did not have to change.
    """
    from .llm import LLMClient, credential_from_env

    cred = credential_from_env()
    return LLMClient(cred) if cred is not None else None


async def llm_client_for(ctx: Any, *, own_key_required: bool = False) -> Any:
    """The model for THIS call: ``X-LLM-*`` headers → the account's stored LLM
    key → the server's environment.

    The server's key backs the credit-metered features (curation, moodboard
    identity, board vision) for every account. Uncharged agent runs on a
    token account must bring their own key or use the ``platform`` gateway
    (``own_key_required``), so a stranger cannot spend the owner's tokens.
    """
    from .llm import LLMClient, LLMError, resolve_credential

    request = getattr(getattr(ctx, "request_context", None), "request", None)
    headers = getattr(request, "headers", None)
    account = await resolve_cached(ctx)
    cred = resolve_credential(headers=headers, provider_keys=account.provider_keys)
    if cred is None:
        raise LLMError(
            "No language model is configured. Send X-LLM-Provider + X-LLM-Api-Key "
            "headers, store one with store_provider_key (any of: "
            "anthropic, openai, google, xai, deepseek, qwen, moonshot, zhipu, minimax, "
            "openrouter, platform, custom), or set ANTHROPIC_API_KEY on the server."
        )
    if own_key_required and not account.is_owner and cred.source == "env" and (
        cred.provider != "platform"
    ):
        raise LLMError(
            "This run uses a language model on your behalf. Bring your own key "
            "(store_provider_key or the X-LLM-* headers) or choose provider "
            "'platform' to meter it in Setwall credits."
        )
    lc = ctx.request_context.lifespan_context
    shared = lc.get("anthropic_client") if isinstance(lc, dict) else None
    if shared is not None and cred.source == "env" and shared.credential.label == cred.label:
        return shared
    return LLMClient(cred)


async def require_owner(ctx: Any) -> Any:
    """Gate for the legacy tool surface: owner-only.

    The legacy tools predate tenancy: they read unscoped tables and spend
    the server's own provider keys, so token accounts are refused outright.
    Token accounts get the account-scoped pipeline tools; this gate keeps
    that boundary.
    """
    from .exceptions import SetwallError

    account = await resolve_cached(ctx)
    if not account.is_owner:
        raise SetwallError(
            "This tool is owner-only. Token accounts use: index_board, "
            "select_references, generate_video, keep_generation, build_moodboard, "
            "plan_shots, index_source, account_status, upgrade_link, "
            "store_provider_key."
        )
    return account


# ─── Helper ───


def _get_lifespan_context(ctx: Context) -> dict[str, Any]:  # type: ignore[type-arg]
    """Extract the lifespan context dict from a tool's Context.

    Args:
        ctx: The FastMCP Context injected into a tool function.

    Returns:
        The dict yielded by the lifespan context manager.
    """
    return cast("dict[str, Any]", ctx.request_context.lifespan_context)


_REMEDIATION: dict[str, str] = {
    "ScraperError": (
        "Try again later, reduce max_pins, or check the board URL "
        "is valid and public."
    ),
    "VisionAnalysisError": (
        "Check your ANTHROPIC_API_KEY, ensure you have API credits, "
        "or retry."
    ),
    "FormatterError": (
        "Ensure the board has been analyzed first. Some analysis "
        "data may be incomplete."
    ),
    "DatabaseError": (
        "Check DATABASE_PATH permissions and disk space. "
        "The database file may be locked."
    ),
    "GenerationError": (
        "Check that the required provider API key is set "
        "(GEMINI_API_KEY, RUNWAYML_API_SECRET, or KLING_ACCESS_KEY/SECRET_KEY) "
        "and that you have credit/quota."
    ),
    "WorkflowError": (
        "Verify the board has been scraped and analyzed. "
        "Check tool inputs against list_workflow_presets."
    ),
    "AuthRequiredError": (
        "Send Authorization: Bearer <token>. A token is returned once, when "
        "the account is created."
    ),
    "SetwallError": (
        "An internal error occurred. Check logs for details "
        "and retry."
    ),
}


def _error_response(
    exc: Exception,
    *,
    partial_results: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Build a structured error response dict from an exception.

    Args:
        exc: The caught exception.
        partial_results: Any partial data collected before the error.
        warnings: Any warnings accumulated before the error.

    Returns:
        A dict with ``error``, ``error_type``, ``message``, and
        ``remediation`` keys, plus optional ``partial_results`` and
        ``warnings``.
    """
    error_type = type(exc).__name__
    remediation = _REMEDIATION.get(error_type, _REMEDIATION["SetwallError"])

    resp: dict[str, Any] = {
        "error": True,
        "error_type": error_type,
        "message": str(exc),
        "remediation": remediation,
    }
    if partial_results:
        resp["partial_results"] = partial_results
    if warnings:
        resp["warnings"] = warnings
    return resp


# ─── Tools ───


@mcp.tool(name="scrape_board")
async def scrape_board_tool(
    board_url: str,
    max_pins: int = 50,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Scrape a Pinterest board and extract pin data with cached images.

    Navigates to the board URL in a headless browser, scrolls
    to load pins, extracts metadata, resolves high-res image URLs, downloads
    and caches images locally, and stores everything in the database.

    Args:
        board_url: Full Pinterest board URL.
        max_pins: Maximum number of pins to extract (default 50).
        ctx: Injected MCP context with lifespan resources.

    Returns:
        Dict with board_id, pin_count, pins list, and any warnings.
    """
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    browser = lc["browser"]
    db = lc["db"]

    warnings: list[str] = []
    stored_pins: list[dict[str, Any]] = []

    try:
        if browser is None:
            return _error_response(
                ScraperError(
                    "The browser fallback is unavailable on this host (Playwright "
                    "did not launch at startup). HTTP-first ingest via index_board "
                    "still works for public boards; to enable the browser path run: "
                    "uv run playwright install chromium"
                )
            )
        max_pins = max(
            1, min(max_pins, int(os.environ.get("SETWALL_MAX_PINS_PER_INGEST", "500")))
        )
        # Scrape the board
        result = await scrape_board(board_url, max_pins=max_pins, browser=browser)
        pins_data: list[dict[str, Any]] = result["pins"]  # type: ignore[assignment]
        warnings = result["warnings"]  # type: ignore[assignment]
        board_title: str | None = result["board_title"]  # type: ignore[assignment]

        # Store board in DB
        scraped_at = datetime.now(UTC).isoformat()
        board_id = await upsert_board(
            db, board_url, board_title, len(pins_data), scraped_at
        )

        # Resolve high-res URLs, download images, and store pins — into the
        # SAME directory the cache cap walks; a dirname(DATABASE_PATH) here
        # once created a second cache the eviction budget could not see.
        from . import storage as _storage

        db_dir = str(_storage.data_dir())

        for pin_data in pins_data:
            try:
                # Resolve highest resolution
                image_url = await resolve_image_url(pin_data["image_url"])

                # Download and cache image
                local_path, content_hash, width, height, _file_size, mime_type = (
                    await download_image(image_url, db_dir)
                )

                # Store pin in DB
                pin_id = await upsert_pin(
                    db,
                    board_id=board_id,
                    pin_url=pin_data["pin_url"],
                    title=pin_data.get("title"),
                    description=pin_data.get("description"),
                    image_url=image_url,
                    local_image_path=local_path,
                    content_hash=content_hash,
                    image_width=width,
                    image_height=height,
                    mime_type=mime_type,
                )

                stored_pins.append({
                    "pin_id": pin_id,
                    "pin_url": pin_data["pin_url"],
                    "title": pin_data.get("title"),
                    "image_url": image_url,
                    "local_image_path": local_path,
                    "content_hash": content_hash,
                    "image_width": width,
                    "image_height": height,
                })
            except Exception as exc:
                logger.warning("Failed to process pin %s: %s", pin_data.get("pin_url"), exc)
                warnings.append(f"Failed to process pin {pin_data.get('pin_url')}: {exc}")

        logger.info("Stored %d pins for board %s", len(stored_pins), board_url)
        _storage.enforce_image_cache_cap()

        return {
            "board_id": board_id,
            "board_url": board_url,
            "board_title": board_title,
            "pin_count": len(stored_pins),
            "pins": stored_pins,
            "warnings": warnings,
        }

    except ScraperError as exc:
        logger.error("ScraperError in scrape_board: %s", exc)
        return _error_response(
            exc,
            partial_results={"pins": stored_pins, "pin_count": len(stored_pins)},
            warnings=warnings,
        )
    except DatabaseError as exc:
        logger.error("DatabaseError in scrape_board: %s", exc)
        return _error_response(
            exc,
            partial_results={"pins": stored_pins, "pin_count": len(stored_pins)},
            warnings=warnings,
        )
    except SetwallError as exc:
        logger.error("SetwallError in scrape_board: %s", exc)
        return _error_response(exc, warnings=warnings)
    except Exception as exc:
        logger.error("Unexpected error in scrape_board: %s", exc, exc_info=True)
        return _error_response(exc, warnings=warnings)


@mcp.tool()
async def analyze_board(
    board_url: str,
    max_pins: int = 50,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Scrape a board (if needed), analyze unanalyzed pins, and compute board analysis.

    If the board has already been scraped, reuses cached pin data. Analyzes
    any pins that haven't been successfully analyzed yet using Claude Vision,
    then computes an aggregate board-level analysis.

    Args:
        board_url: Full Pinterest board URL.
        max_pins: Maximum number of pins to extract if scraping is needed.
        ctx: Injected MCP context with lifespan resources.

    Returns:
        Dict with board_analysis and pin_analyses list.
    """
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    anthropic_client = await llm_client_for(ctx)

    warnings: list[str] = []

    try:
        # Check if board already scraped
        board = await get_board_by_url(db, board_url)
        if board is None:
            # Scrape first
            scrape_result = await scrape_board_tool(board_url, max_pins=max_pins, ctx=ctx)
            if scrape_result.get("error"):
                return cast("dict[str, Any]", scrape_result)
            board = await get_board_by_url(db, board_url)
            if board is None:
                return _error_response(
                    DatabaseError(f"Board not found after scraping: {board_url}"),
                )

        board_id: int = board["id"]
        board_title: str | None = board.get("title")

        # Get unanalyzed pins — capped per call: each is a full vision call on
        # the server's Anthropic key (x2 with retry), so the spend per call
        # is bounded. The remainder is reported,
        # not silently dropped; call again to continue.
        vision_cap = int(os.environ.get("SETWALL_MAX_VISION_PER_CALL", "200"))
        unanalyzed = await get_unanalyzed_pins(db, board_id)
        deferred = max(0, len(unanalyzed) - vision_cap)
        unanalyzed = unanalyzed[:vision_cap]
        if deferred:
            logger.warning(
                "analyze_board capped at %d pins this call; %d deferred for %s",
                vision_cap, deferred, board_url,
            )
        logger.info("Found %d unanalyzed pins for board %s", len(unanalyzed), board_url)

        # Build Pin objects for analysis
        pins_to_analyze: list[Pin] = []
        for row in unanalyzed:
            pins_to_analyze.append(Pin(
                pin_url=row["pin_url"],
                title=row.get("title"),
                description=row.get("description"),
                image_url=row["image_url"],
                local_image_path=row.get("local_image_path"),
                content_hash=row.get("content_hash"),
                image_width=row.get("image_width"),
                image_height=row.get("image_height"),
            ))

        # Analyze unanalyzed pins
        new_analyses: list[PinAnalysis] = []
        if pins_to_analyze:
            new_analyses = await analyze_board_images(pins_to_analyze, anthropic_client)

            # Store analyses in DB
            for pa in new_analyses:
                # Find pin_id from DB
                all_pins = await get_pins_by_board(db, board_id)
                pin_row = next(
                    (p for p in all_pins if p["pin_url"] == pa.pin.pin_url), None
                )
                if pin_row is None:
                    continue

                analysis_json = pa.analysis.model_dump_json() if pa.analysis else "{}"
                await upsert_pin_analysis(
                    db,
                    pin_id=pin_row["id"],
                    analysis_json=analysis_json,
                    mood=pa.analysis.mood if pa.analysis else None,
                    style=pa.analysis.style if pa.analysis else None,
                    color_temperature=(
                        pa.analysis.color_temperature.value if pa.analysis else None
                    ),
                    composition=pa.analysis.composition if pa.analysis else None,
                    saturation_level=(
                        pa.analysis.saturation_level.value if pa.analysis else None
                    ),
                    era_aesthetic=pa.analysis.era_aesthetic if pa.analysis else None,
                    status=pa.status.value,
                    error_message=pa.error_message,
                    model_used=pa.model_used,
                    analyzed_at=(
                        pa.analyzed_at.isoformat() if pa.analyzed_at else None
                    ),
                )

        # Track failed analyses
        failed_count = sum(
            1 for pa in new_analyses if pa.status == AnalysisStatus.FAILED
        )
        if failed_count > 0:
            warnings.append(
                f"{failed_count} pin(s) failed vision analysis and were skipped."
            )

        # Gather all successful analyses for board aggregation
        all_pins = await get_pins_by_board(db, board_id)
        all_pin_analyses: list[PinAnalysis] = []
        for pin_row in all_pins:
            pa_row = await db_get_pin_analysis(db, pin_row["id"])
            pin = Pin(
                pin_url=pin_row["pin_url"],
                title=pin_row.get("title"),
                description=pin_row.get("description"),
                image_url=pin_row["image_url"],
                local_image_path=pin_row.get("local_image_path"),
                content_hash=pin_row.get("content_hash"),
                image_width=pin_row.get("image_width"),
                image_height=pin_row.get("image_height"),
            )
            if pa_row and pa_row["status"] == "success":
                analysis = ImageAnalysis.model_validate_json(pa_row["analysis_json"])
                all_pin_analyses.append(PinAnalysis(
                    pin=pin,
                    analysis=analysis,
                    status=AnalysisStatus.SUCCESS,
                    analyzed_at=pa_row.get("analyzed_at"),
                    model_used=pa_row.get("model_used"),
                ))
            elif pa_row:
                all_pin_analyses.append(PinAnalysis(
                    pin=pin,
                    status=AnalysisStatus(pa_row["status"]),
                    error_message=pa_row.get("error_message"),
                ))
            else:
                all_pin_analyses.append(PinAnalysis(pin=pin))

        # Compute board analysis
        board_analysis = compute_board_analysis(board_url, board_title, all_pin_analyses)

        # Store board analysis
        await upsert_board_analysis(
            db,
            board_id=board_id,
            analysis_json=board_analysis.model_dump_json(),
            computed_at=board_analysis.computed_at.isoformat(),
        )

        # Update board status
        await db.execute(
            "UPDATE boards SET analysis_status = ? WHERE id = ?",
            ("success", board_id),
        )
        await db.commit()

        result: dict[str, Any] = {
            "board_analysis": board_analysis.model_dump(mode="json"),
            "pin_analyses": [pa.model_dump(mode="json") for pa in all_pin_analyses],
        }
        if warnings:
            result["warnings"] = warnings
        return result

    except ScraperError as exc:
        logger.error("ScraperError in analyze_board: %s", exc)
        return _error_response(exc, warnings=warnings)
    except VisionAnalysisError as exc:
        logger.error("VisionAnalysisError in analyze_board: %s", exc)
        return _error_response(exc, warnings=warnings)
    except DatabaseError as exc:
        logger.error("DatabaseError in analyze_board: %s", exc)
        return _error_response(exc, warnings=warnings)
    except SetwallError as exc:
        logger.error("SetwallError in analyze_board: %s", exc)
        return _error_response(exc, warnings=warnings)
    except Exception as exc:
        logger.error("Unexpected error in analyze_board: %s", exc, exc_info=True)
        return _error_response(exc, warnings=warnings)


@mcp.tool()
async def get_board_analysis(
    board_url: str,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Retrieve cached board analysis from the database.

    Returns the previously computed aggregate analysis for a board. If the
    board hasn't been analyzed yet, returns an error with guidance.

    Args:
        board_url: Full Pinterest board URL.
        ctx: Injected MCP context with lifespan resources.

    Returns:
        Dict with board_analysis, or error if not yet analyzed.
    """
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]

    try:
        board = await get_board_by_url(db, board_url)
        if board is None:
            return {
                "error": True,
                "error_type": "NotFound",
                "message": f"Board not found: {board_url}",
                "remediation": "Use scrape_board or analyze_board first.",
            }

        analysis_row = await db_get_board_analysis(db, board["id"])
        if analysis_row is None:
            return {
                "error": True,
                "error_type": "NotAnalyzed",
                "message": f"Board has not been analyzed yet: {board_url}",
                "remediation": "Use analyze_board to analyze the board first.",
            }

        board_analysis = BoardAnalysis.model_validate_json(analysis_row["analysis_json"])
        return {"board_analysis": board_analysis.model_dump(mode="json")}

    except DatabaseError as exc:
        logger.error("DatabaseError in get_board_analysis: %s", exc)
        return _error_response(exc)
    except SetwallError as exc:
        logger.error("SetwallError in get_board_analysis: %s", exc)
        return _error_response(exc)
    except Exception as exc:
        logger.error("Unexpected error in get_board_analysis: %s", exc, exc_info=True)
        return _error_response(exc)


@mcp.tool()
async def format_for_model(
    board_url: str,
    target_model: str,
    options: dict[str, Any] | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Format board analysis for a specific generative AI model.

    Retrieves the cached board analysis and dispatches to the appropriate
    formatter based on target_model. Supported targets: runway, midjourney,
    comfyui, openai, kling, chatgpt.

    Args:
        board_url: Full Pinterest board URL.
        target_model: One of the TargetModel enum values.
        options: Optional model-specific overrides (e.g. duration, seed).
        ctx: Injected MCP context with lifespan resources.

    Returns:
        Model-specific formatted output dict.
    """
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]

    try:
        # Validate target model
        try:
            model_enum = TargetModel(target_model)
        except ValueError:
            valid = [m.value for m in TargetModel]
            return {
                "error": True,
                "error_type": "InvalidModel",
                "message": f"Invalid target_model: {target_model}",
                "valid_models": valid,
                "remediation": f"Use one of: {', '.join(valid)}",
            }

        # Get board analysis
        board = await get_board_by_url(db, board_url)
        if board is None:
            return {
                "error": True,
                "error_type": "NotFound",
                "message": f"Board not found: {board_url}",
                "remediation": "Use analyze_board first.",
            }

        analysis_row = await db_get_board_analysis(db, board["id"])
        if analysis_row is None:
            return {
                "error": True,
                "error_type": "NotAnalyzed",
                "message": f"Board has not been analyzed yet: {board_url}",
                "remediation": "Use analyze_board first.",
            }

        board_analysis = BoardAnalysis.model_validate_json(analysis_row["analysis_json"])

        # Dispatch to formatter
        formatter = FORMATTERS.get(model_enum.value)
        if formatter is None:
            return {
                "error": True,
                "error_type": "FormatterNotFound",
                "message": f"No formatter registered for: {target_model}",
                "remediation": "This is an internal error. The formatter module may not be loaded.",
            }

        result = formatter.format(board_analysis, options or {})

        # Include warnings if the formatter added any
        warnings: list[str] = []
        if board_analysis.failed_pins > 0:
            warnings.append(
                f"Board analysis is based on {board_analysis.analyzed_pins} of "
                f"{board_analysis.total_pins} pins ({board_analysis.failed_pins} failed)."
            )
        if warnings:
            result["warnings"] = warnings

        return result

    except FormatterError as exc:
        logger.error("FormatterError in format_for_model: %s", exc)
        return _error_response(exc)
    except DatabaseError as exc:
        logger.error("DatabaseError in format_for_model: %s", exc)
        return _error_response(exc)
    except SetwallError as exc:
        logger.error("SetwallError in format_for_model: %s", exc)
        return _error_response(exc)
    except Exception as exc:
        logger.error("Unexpected error in format_for_model: %s", exc, exc_info=True)
        return _error_response(exc)


def _row_or_none(row: dict[str, Any] | None, key: str = "id") -> int | None:
    if row is None:
        return None
    return row.get(key)


@mcp.tool()
async def list_workflow_presets(
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """List the available end-to-end workflow presets the suite can run."""
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    return {"presets": available_presets()}


@mcp.tool()
async def cinematic_prompt(
    subject: str,
    action: str = "",
    environment: str = "",
    shot_type: str = "ms",
    focal_length: str = "portrait_50",
    lighting: str = "golden_hour",
    medium: str = "35mm",
    mood: str = "",
    palette: list[str] | None = None,
    reference: str = "",
    motion: str = "locked off",
    extra: str = "",
    aspect_ratio: str = "16:9",
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Festival-grade cinematic prompt from a minimal brief.

    Distils what wins at AI film festivals — narrative coherence,
    cinematographic camera language, tactile medium, clean negative —
    into a single structured prompt ready to hand to Nano Banana /
    Runway / Kling.

    Vocabulary keys (or pass free prose to override):
        ``shot_type``: ews, ws, ms, mcu, cu, ecu, ots, pov, two_shot, insert, establishing.
        ``focal_length``: anamorphic, wide_24, wide_35, portrait_50, portrait_85, tele_135, macro.
        ``lighting``: golden_hour, blue_hour, rembrandt, split, high_key, low_key,
            practicals, natural_window, stage, moonlight.
        ``medium``: 35mm, 16mm, super_8, vhs, digital_arri, digital_red, imax,
            polaroid, music_video.
        ``reference``: deakins, lubezki, doyle, khondji, kaminski, willis — or free
            prose like "in the style of Wong Kar-wai's Chungking Express".
    """
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    brief = PromptBrief(
        subject=subject,
        action=action,
        environment=environment,
        shot_type=shot_type,
        focal_length=focal_length,
        lighting=lighting,
        medium=medium,
        mood=mood,
        palette=tuple(palette or ()),
        reference=reference,
        motion=motion,
        extra=extra,
        aspect_ratio=aspect_ratio,
    )
    cp = synthesize_cinematic_prompt(brief)
    return {
        "text": cp.text,
        "negative": cp.negative,
        "parts": cp.parts,
    }


@mcp.tool()
async def festival_shot_recipe(
    recipe: str,
    subject: str = "",
    environment: str = "",
    vibe: str = "indie",
    lighting: str = "stage",
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """One-call festival-grade shot recipe. Picks a strong default frame.

    Recipes:
        - ``portrait_intro``: opening MCU portrait, 85mm, Rembrandt key, slow dolly.
        - ``establishing``: wide establishing shot, 35mm, atmospheric.
        - ``performance_close``: anamorphic CU of a performer, music-video grade.
    """
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    if recipe == "portrait_intro":
        brief = festival_recipe_portrait_intro(
            subject=subject, environment=environment, vibe=vibe,
        )
    elif recipe == "establishing":
        brief = festival_recipe_establishing(environment=environment, vibe=vibe)
    elif recipe == "performance_close":
        brief = festival_recipe_performance_close(
            subject=subject, lighting=lighting,
        )
    else:
        return {
            "error": True,
            "error_type": "UnknownRecipe",
            "message": f"Unknown recipe {recipe!r}",
            "valid_recipes": ["portrait_intro", "establishing", "performance_close"],
        }
    cp = synthesize_cinematic_prompt(brief)
    return {"text": cp.text, "negative": cp.negative, "parts": cp.parts}


@mcp.tool()
async def run_workflow(
    preset: str,
    inputs: dict[str, Any] | None = None,
    board_url: str | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Run a named workflow preset end-to-end.

    Examples of ``preset``: ``environment_from_board``, ``shot_from_board``,
    ``scene_pack``, ``board_to_visual_direct`` (image-only, no text middle
    step).

    Args:
        preset: Preset name from list_workflow_presets.
        inputs: Preset-specific keyword inputs.
        board_url: Source Pinterest board (most presets require it).
    """
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    anthropic_client = await llm_client_for(ctx)
    try:
        return await run_preset(
            preset,
            db=db,
            anthropic_client=anthropic_client,
            board_url=board_url,
            inputs=inputs or {},
        )
    except WorkflowError as exc:
        return _error_response(exc)
    except GenerationError as exc:
        return _error_response(exc)
    except SetwallError as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("Unexpected error in run_workflow")
        return _error_response(exc)


@mcp.tool()
async def generate_environment(
    board_url: str,
    setting: str,
    aspect_ratio: str = "16:9",
    seed: int | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Generate an empty environment plate sourced from the board."""
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    return cast("dict[str, Any]", await run_workflow(
        preset="environment_from_board",
        inputs={"setting": setting, "aspect_ratio": aspect_ratio, "seed": seed},
        board_url=board_url,
        ctx=ctx,
    ))


@mcp.tool()
async def compose_shot(
    board_url: str,
    setting: str,
    action: str,
    aspect_ratio: str = "16:9",
    seed: int | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Compose a single still (Nano Banana) without animating it."""
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        board = await get_board_by_url(db, board_url)
        if board is None:
            return _error_response(WorkflowError(f"Board not found: {board_url}"))
        analysis_row = await db_get_board_analysis(db, board["id"])
        if analysis_row is None:
            return _error_response(WorkflowError(f"Board not analyzed: {board_url}"))
        analysis = BoardAnalysis.model_validate_json(analysis_row["analysis_json"])

        subject = f"{setting}. {action}."
        bundle = FORMATTERS["nano_banana"].format(
            analysis, {"subject": subject, "aspect_ratio": aspect_ratio, "seed": seed},
        )
        nb = NanoBananaClient()
        result = await nb.generate(
            prompt=bundle["prompt"],
            negative_prompt=bundle.get("negative_prompt"),
            aspect_ratio=aspect_ratio,
            seed=seed,
        )
        store = AssetStore(db)
        asset_id = await store.save_image(
            result.image_bytes,
            kind=AssetKind.SHOT_STILL.value,
            mime_type=result.mime_type,
            source_model=result.model,
            prompt=result.prompt,
            board_id=board["id"],
        )
        stored = await db_get_asset(db, asset_id)
        if stored is None:  # pragma: no cover - written one statement ago
            return _error_response(WorkflowError(f"Asset not found: {asset_id}"))
        return {
            "asset_id": asset_id,
            "local_path": stored["local_path"],
            "prompt": result.prompt,
            "model": result.model,
        }
    except GenerationError as exc:
        return _error_response(exc)
    except SetwallError as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("compose_shot crashed")
        return _error_response(exc)


@mcp.tool()
async def animate_shot(
    still_asset_id: int,
    motion_prompt: str,
    video_model: str = "runway",
    aspect_ratio: str = "16:9",
    duration: int = 5,
    seed: int | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Animate a previously composed still into video via Runway or Kling."""
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        still = await db_get_asset(db, still_asset_id)
        if still is None:
            return _error_response(WorkflowError(f"Asset not found: {still_asset_id}"))
        still_path = still["local_path"]

        if video_model == "runway":
            ratio = "1280:720" if aspect_ratio in ("16:9", "1920:1080") else aspect_ratio
            runway = RunwayClient()
            job = await runway.image_to_video(
                prompt_image=still_path,
                prompt_text=motion_prompt,
                ratio=ratio,
                duration=duration,
                seed=seed,
            )
            source_model = f"runway/{job.model}"
        elif video_model == "kling":
            kling = KlingClient()
            kling_job = await kling.image_to_video(
                prompt=motion_prompt,
                image=still_path,
                duration=duration,
            )
            source_model = f"kling/{kling_job.model}"
        else:
            return _error_response(
                WorkflowError(f"Unsupported video_model: {video_model}")
            )

        if not job.video_url:
            return _error_response(GenerationError(f"{video_model} returned no video URL"))

        store = AssetStore(db)
        asset_id = await store.save_video(
            job.video_url,
            kind=AssetKind.SHOT_VIDEO.value,
            duration_seconds=job.duration_seconds or float(duration),
            source_model=source_model,
            prompt=motion_prompt,
            board_id=still.get("board_id"),
            parent_asset_id=still_asset_id,
            metadata_json=json.dumps({
                "task_id": job.task_id, "video_model": video_model,
            }),
        )
        row = await db_get_asset(db, asset_id)
        return {
            "asset_id": asset_id,
            "local_path": row["local_path"] if row else None,
            "video_url": job.video_url,
            "task_id": job.task_id,
            "duration_seconds": job.duration_seconds,
        }
    except GenerationError as exc:
        return _error_response(exc)
    except SetwallError as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("animate_shot crashed")
        return _error_response(exc)


async def _select_pins(
    db: Any,
    board_id: int,
    *,
    query: str | None,
    num_pins: int,
) -> list[dict[str, Any]]:
    """Pick pins from a board, ranked by query relevance when one is given."""
    pins = await get_pins_by_board(db, board_id)
    pins_with_images = [p for p in pins if p.get("local_image_path")]
    if not query:
        return pins_with_images[: max(1, min(num_pins, 16))]

    # Bring per-pin analyses into scope via the search helper (returns joined rows).
    analysis_rows = await search_pin_analyses(db, "", board_url=None)
    by_pin_url = {r["pin_url"]: r for r in analysis_rows}
    enriched: list[dict[str, Any]] = []
    for p in pins_with_images:
        row = by_pin_url.get(p["pin_url"])
        if row and row.get("analysis_json"):
            enriched.append({**p, "analysis_json": row["analysis_json"]})
    ranked = rank_pins_by_query(enriched, query, limit=num_pins)
    if ranked:
        return ranked
    return pins_with_images[: max(1, min(num_pins, 16))]


@mcp.tool()
async def board_to_visual(
    board_url: str,
    instruction: str | None = None,
    query: str | None = None,
    aspect_ratio: str = "16:9",
    num_pins: int = 6,
    seed: int | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Translate a Pinterest board directly into a single new image — no text middle step.

    The board's pin images themselves are sent to Nano Banana as reference
    inputs (image-only conditioning). Only a minimal action ``instruction``
    is included.

    Args:
        board_url: Source Pinterest board (must have been scraped).
        instruction: Optional short directive. Defaults to a fusion instruction.
        query: Optional free-form query — when given, only pins matching the
            query (by subjects / atmosphere / mood / etc.) are used as
            references. Requires the board to have been analyzed.
        aspect_ratio: Output AR.
        num_pins: How many pin images to use as direct visual conditioning.
        seed: Optional seed for reproducibility.
    """
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        board = await get_board_by_url(db, board_url)
        if board is None:
            return _error_response(
                WorkflowError(f"Board not found: {board_url}. Run scrape_board first.")
            )
        selected = await _select_pins(db, board["id"], query=query, num_pins=num_pins)
        if not selected:
            return _error_response(
                WorkflowError(f"Board has no usable pin images: {board_url}")
            )

        from . import storage as _storage

        reference_paths: list[str | bytes] = [
            resolved
            for p in selected
            if (resolved := _storage.resolve_cached_image(p["local_image_path"])) is not None
        ]

        directive = instruction or (
            "Synthesize a single new image that visually fuses the qualities of "
            "these reference images: their palette, lighting, mood, textures, "
            "composition, and atmosphere. Do not copy any one reference — "
            "create a new scene that feels like it belongs to the same world."
        )

        nb = NanoBananaClient()
        result = await nb.generate(
            prompt=directive,
            reference_images=reference_paths,
            aspect_ratio=aspect_ratio,
            seed=seed,
        )
        store = AssetStore(db)
        asset_id = await store.save_image(
            result.image_bytes,
            kind=AssetKind.SHOT_STILL.value,
            mime_type=result.mime_type,
            source_model=result.model,
            prompt=directive,
            board_id=board["id"],
            metadata_json=json.dumps({
                "mode": "image_only_fusion",
                "reference_pin_count": len(reference_paths),
                "reference_pin_urls": [p["pin_url"] for p in selected],
                "aspect_ratio": aspect_ratio,
            }),
        )
        row = await db_get_asset(db, asset_id)
        return {
            "asset_id": asset_id,
            "local_path": row["local_path"] if row else None,
            "model": result.model,
            "reference_pin_count": len(reference_paths),
            "reference_pin_urls": [p["pin_url"] for p in selected],
            "match_scores": [p.get("_match_score") for p in selected],
            "instruction": directive,
            "query": query,
            "image_bytes": len(result.image_bytes),
        }
    except GenerationError as exc:
        return _error_response(exc)
    except SetwallError as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("board_to_visual crashed")
        return _error_response(exc)


@mcp.tool()
async def picture_to_picture(
    instruction: str,
    source_asset_id: int | None = None,
    source_path: str | None = None,
    extra_reference_asset_ids: list[int] | None = None,
    extra_reference_paths: list[str] | None = None,
    aspect_ratio: str = "1:1",
    seed: int | None = None,
    board_url: str | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Edit one image into another via Nano Banana (image+text → image).

    Pass either ``source_asset_id`` (a previously generated asset row) or
    ``source_path`` (any local image). Add ``extra_reference_*`` images to
    do multi-image fusion (e.g. subject + environment).
    """
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        refs: list[str] = []
        if source_asset_id:
            row = await db_get_asset(db, source_asset_id)
            if row is None:
                return _error_response(WorkflowError(f"Asset not found: {source_asset_id}"))
            refs.append(row["local_path"])
        if source_path:
            refs.append(source_path)
        for aid in extra_reference_asset_ids or []:
            row = await db_get_asset(db, aid)
            if row:
                refs.append(row["local_path"])
        for p in extra_reference_paths or []:
            refs.append(p)
        if not refs:
            return _error_response(
                WorkflowError("picture_to_picture requires a source image (asset id or path)")
            )

        board_id: int | None = None
        if board_url:
            board = await get_board_by_url(db, board_url)
            board_id = board["id"] if board else None

        nb = NanoBananaClient()
        result = await nb.generate(
            prompt=instruction,
            reference_images=list(refs),
            aspect_ratio=aspect_ratio,
            seed=seed,
        )
        store = AssetStore(db)
        asset_id = await store.save_image(
            result.image_bytes,
            kind=AssetKind.REFERENCE.value,
            mime_type=result.mime_type,
            source_model=result.model,
            prompt=result.prompt,
            board_id=board_id,
            parent_asset_id=source_asset_id,
            metadata_json=json.dumps({"mode": "picture_to_picture", "ref_count": len(refs)}),
        )
        row = await db_get_asset(db, asset_id)
        return {
            "asset_id": asset_id,
            "local_path": row["local_path"] if row else None,
            "model": result.model,
            "prompt": result.prompt,
        }
    except GenerationError as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("picture_to_picture crashed")
        return _error_response(exc)


@mcp.tool()
async def video_to_video(
    motion_prompt: str,
    source_asset_id: int | None = None,
    source_video_url: str | None = None,
    source_video_path: str | None = None,
    model: str = "seedance2_5",
    aspect_ratio: str = "16:9",
    duration: int = 5,
    seed: int | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Transform an input video into a new video via Runway video-to-video.

    Provide exactly one of: a previously generated ``source_asset_id`` whose
    asset is a video, a public ``source_video_url``, or a local
    ``source_video_path``. The motion / style is steered by ``motion_prompt``.
    """
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        video_uri: str | None = None
        parent_id: int | None = None
        board_id: int | None = None
        if source_asset_id:
            row = await db_get_asset(db, source_asset_id)
            if row is None:
                return _error_response(WorkflowError(f"Asset not found: {source_asset_id}"))
            video_uri = row["local_path"]
            parent_id = source_asset_id
            board_id = row.get("board_id")
        elif source_video_url:
            video_uri = source_video_url
        elif source_video_path:
            video_uri = source_video_path
        if not video_uri:
            return _error_response(
                WorkflowError("video_to_video requires one of: source_asset_id, "
                              "source_video_url, source_video_path")
            )

        ratio = "1280:720" if aspect_ratio in ("16:9", "1920:1080") else aspect_ratio
        client = RunwayClient()
        job = await client.video_to_video(
            video_uri=video_uri,
            prompt_text=motion_prompt,
            model=model,
            ratio=ratio,
            duration=duration,
            seed=seed,
        )
        if not job.video_url:
            return _error_response(GenerationError("Runway v2v returned no video URL"))

        store = AssetStore(db)
        asset_id = await store.save_video(
            job.video_url,
            kind=AssetKind.SHOT_VIDEO.value,
            duration_seconds=job.duration_seconds or float(duration),
            source_model=f"runway/{job.model}",
            prompt=motion_prompt,
            board_id=board_id,
            parent_asset_id=parent_id,
            metadata_json=json.dumps({"task_id": job.task_id, "mode": "video_to_video"}),
        )
        row = await db_get_asset(db, asset_id)
        return {
            "asset_id": asset_id,
            "local_path": row["local_path"] if row else None,
            "video_url": job.video_url,
            "task_id": job.task_id,
            "duration_seconds": job.duration_seconds,
        }
    except GenerationError as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("video_to_video crashed")
        return _error_response(exc)


@mcp.tool()
async def get_asset(
    asset_id: int,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Fetch a single generated asset row by id."""
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        row = await db_get_asset(db, asset_id)
        if row is None:
            return _error_response(WorkflowError(f"Asset not found: {asset_id}"))
        if row.get("metadata_json"):
            try:
                row["metadata"] = json.loads(row["metadata_json"])
            except (json.JSONDecodeError, TypeError):
                row["metadata"] = {}
        return row
    except Exception as exc:
        logger.exception("get_asset crashed")
        return _error_response(exc)


@mcp.tool()
async def list_assets_tool(
    kind: str | None = None,
    board_url: str | None = None,
    workflow_run_id: int | None = None,
    limit: int = 100,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """List generated assets with filters: kind, board, workflow run."""
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        board_id: int | None = None
        if board_url:
            board = await get_board_by_url(db, board_url)
            board_id = board["id"] if board else None
        rows = await db_list_assets(
            db,
            kind=kind,
            board_id=board_id,
            workflow_run_id=workflow_run_id,
            limit=max(1, min(limit, 500)),
        )
        return {"count": len(rows), "assets": rows}
    except Exception as exc:
        logger.exception("list_assets crashed")
        return _error_response(exc)


@mcp.tool()
async def get_workflow_run_tool(
    workflow_run_id: int,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Inspect a workflow run row including all completed steps and asset ids."""
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        row = await get_workflow_run(db, workflow_run_id)
        if row is None:
            return _error_response(WorkflowError(f"Workflow run not found: {workflow_run_id}"))
        for col in ("inputs_json", "steps_json", "asset_ids_json"):
            if row.get(col):
                with suppress(json.JSONDecodeError, TypeError):
                    row[col.replace("_json", "")] = json.loads(row[col])
        return row
    except Exception as exc:
        logger.exception("get_workflow_run crashed")
        return _error_response(exc)


@mcp.tool()
async def list_workflow_runs_tool(
    preset: str | None = None,
    status: str | None = None,
    limit: int = 50,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """List recent workflow runs with optional preset/status filters."""
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        rows = await list_workflow_runs(
            db, preset=preset, status=status, limit=max(1, min(limit, 500)),
        )
        return {"count": len(rows), "runs": rows}
    except Exception as exc:
        logger.exception("list_workflow_runs crashed")
        return _error_response(exc)


@mcp.tool()
async def list_boards(
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """List all scraped boards with their analysis status.

    Returns a summary of every board in the database, including pin counts
    and whether analysis has been completed.

    Args:
        ctx: Injected MCP context with lifespan resources.

    Returns:
        Dict with list of board summaries.
    """
    # Legacy surface: owner-only (unscoped tables, server keys).
    await require_owner(ctx)
    lc = _get_lifespan_context(ctx)
    db = lc["db"]

    try:
        boards = await list_all_boards(db)

        board_summaries = []
        for b in boards:
            board_summaries.append({
                "board_url": b["url"],
                "title": b.get("title"),
                "pin_count": b.get("pin_count", 0),
                "total_pins": b.get("total_pins", 0),
                "analyzed_pins": b.get("analyzed_pins", 0),
                "has_board_analysis": bool(b.get("has_board_analysis", 0)),
                "analysis_status": b.get("analysis_status", "pending"),
                "scraped_at": b.get("scraped_at"),
            })

        return {"count": len(board_summaries), "boards": board_summaries}

    except DatabaseError as exc:
        logger.error("DatabaseError in list_boards: %s", exc)
        return _error_response(exc)
    except SetwallError as exc:
        logger.error("SetwallError in list_boards: %s", exc)
        return _error_response(exc)
    except Exception as exc:
        logger.error("Unexpected error in list_boards: %s", exc, exc_info=True)
        return _error_response(exc)
