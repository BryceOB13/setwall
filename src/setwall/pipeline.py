"""The three tools that make Setwall do its job end to end.

``index_board`` ingests and embeds. ``select_references`` chooses and orders the
pictures for a scene. ``generate_video`` sends those pixels to a model.

They are separated on purpose: selection returns exactly what would be sent, and
what it cost nothing to compute, so a caller can look before spending. Only
``generate_video`` touches a provider, and generation is always billed to the
caller's own key.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, cast

import numpy as np

# FastMCP evaluates tool annotations at runtime, so Context must be a real import
# rather than a type-checking one — ruff's TC002 is wrong for this file.
from mcp.server.fastmcp import Context  # noqa: TC002

from . import storage
from .database import get_board_by_url, get_pins_by_board
from .embedding import CohereEmbedder, QueryVectorCache, VectorStore, get_embedder_registry
from .exceptions import GenerationError, SetwallError
from .generation import (
    Capability,
    GenParams,
    ImageRef,
    OverflowPolicy,
    TransportResolver,
    generate_with_routing,
    get_registry,
    pack_for_model,
    resolve_params,
)
from .generation.adapters import FalAdapter, HiggsfieldAdapter, RunwayAdapter
from .generation.job import JobState
from .managed import active_policy, count_managed_renders, managed_eligible, stamp_receipt
from .projects import ProjectStore, SourceType
from .projects.worlds import (
    create_world as _create_world,
)
from .projects.worlds import (
    list_worlds as _list_worlds,
)
from .projects.worlds import (
    rename_world as _rename_world,
)
from .projects.worlds import (
    scope_hashes,
)
from .projects.worlds import (
    suggest_worlds as _suggest_worlds,
)
from .receipt import generation_receipt, render_receipt_text
from .selection import OrderStrategy, curation, propensity
from .selection import select_references as rank_references
from .selection.emission import UnknownDestinationError, explain_order, preview_emission
from .server import (
    _error_response,
    _get_lifespan_context,
    llm_client_for,
    mcp,
    resolve_cached,
    scrape_board_tool,
)

logger = logging.getLogger(__name__)

_QUERY_CACHE = QueryVectorCache()

# Generations currently on the wire, keyed by what makes two calls "the same
# video". A render takes minutes; an MCP client that times out and retries
# would otherwise buy the identical video twice at full price while the first
# is still rendering. In-process on purpose: this server is single-process
# today, and a table would outlive crashes that also killed the render.
_IN_FLIGHT: set[tuple[str, str, str, str, str | None]] = set()

VIDEO_BYTES_SURCHARGE_REFS = 25
"""References charged for KEEPING a video's bytes, on top of its keyframes.

Storage expressed in the reference unit: the sample videos this was sized
from average 2.9MB on disk and a kept reference is about 126KB, so 25
references is about 3.2MB, roughly one clip. Keeping keyframes only adds no
surcharge on any tier.
"""


def _embedder() -> CohereEmbedder:
    """Build the active embedder.

    Raises:
        SetwallError: If the configured model has no adapter.
    """
    profile = get_embedder_registry().active()
    if profile.provider != "cohere":
        raise SetwallError(
            f"No adapter wired for embedding provider {profile.provider!r}. "
            f"Set EMBEDDING_MODEL to a cohere/* profile."
        )
    return CohereEmbedder(profile)


class _SystemRead:
    """The caller for a board read that belongs to no request.

    Only the sync scheduler passes it, for boards it reconciles on its own
    timer. It reads as the owner does and is never metered. A tool never
    passes it: every tool resolves the calling account first.
    """

    is_owner = True
    id = "local-owner"


SYSTEM_READ = _SystemRead()


async def _board_hashes(
    db: Any, board_url: str, account: Any
) -> tuple[list[str], dict[str, ImageRef]]:
    """Content hashes and image references for one scraped board.

    Pins whose cached file has gone missing are skipped rather than raising —
    a stale cache entry should cost one image, not the whole board. Their
    origin URL is still recorded, so a future pass can re-fetch them.

    This is the read-scoping chokepoint for multi-account deployments: every
    account-scoped tool loads a board through here, so the ownership check
    lives here once. ``account`` is required and ``None`` is refused, so a
    caller that forgets it fails closed instead of reading across accounts.
    The machine's owner and ``SYSTEM_READ`` (the sync scheduler) see
    everything; a token account sees only its own boards. Rows with no owner
    predate tenancy and belong to the owner. The check is application code,
    not a database constraint.
    """
    if account is None:
        raise SetwallError("Internal error: a board read was attempted without an account.")
    board = await get_board_by_url(db, board_url)
    if board is None:
        raise SetwallError(f"Board not indexed yet: {board_url}. Run index_board first.")
    if not account.is_owner:
        board_owner = board.get("owner_id") or "local-owner"
        if board_owner != account.id:
            raise SetwallError(
                f"Board {board_url} is not indexed on this account. Run "
                f"index_board yourself — embeddings dedup by content, so shared "
                f"public images cost nothing to re-keep."
            )

    hashes: list[str] = []
    refs: dict[str, ImageRef] = {}
    missing_files = 0
    for pin in await get_pins_by_board(db, board["id"]):
        content_hash = pin.get("content_hash")
        if not content_hash:
            continue
        local = storage.resolve_cached_image(pin.get("local_image_path"))
        if not local or not Path(local).is_file():
            missing_files += 1
            continue
        hashes.append(content_hash)
        refs[content_hash] = ImageRef.from_pin(local, pin.get("image_url"))

    if missing_files:
        logger.warning(
            "%d pin(s) on %s have no cached file and were skipped; re-scrape to restore them",
            missing_files, board_url,
        )
    return hashes, refs


async def _embed_metered(
    lc: dict[str, Any], account: Any, store: VectorStore,
    missing: list[str], refs: dict[str, ImageRef], *, kind: str,
    extra_reserve: int = 0,
) -> int:
    """Reserve-before-embed: the charge is the gate, the Cohere call follows.

    Invariant: no vector is stored that was not reserved first. Charging
    after the embed would leave stored vectors unpaid whenever the charge
    failed, and a re-run would find nothing missing to charge. Reserving first
    means a refused account costs the server nothing, and a shortfall
    (put_many storing fewer than reserved) is released back atomically.
    """
    if not missing:
        # extra_reserve (the kept-video surcharge) still has to be paid even
        # when every frame was already in the store.
        if extra_reserve and not account.is_owner:
            await lc["accounts"].charge_refs(account.id, extra_reserve, kind=kind)
        return 0
    reserve = len(missing) + extra_reserve
    if not account.is_owner:
        await lc["accounts"].charge_refs(account.id, reserve, kind=kind)
    try:
        embedder = _embedder()
        vectors = await embedder.embed_images([refs[h] for h in missing])
        embedded = await store.put_many(missing, vectors)
    except Exception:
        if not account.is_owner:
            await lc["accounts"].release_refs(account.id, reserve, kind=f"{kind}:release")
        raise
    shortfall = len(missing) - embedded
    if shortfall > 0 and not account.is_owner:
        await lc["accounts"].release_refs(account.id, shortfall, kind=f"{kind}:release")
    return embedded


def _cleanup_downloaded_video(scope: dict[str, Any]) -> None:
    """Best-effort unlink of a video THIS call downloaded, on its failure path.

    Only bytes this call fetched are removed; a caller-supplied local file
    is left alone. Invariant: a refused keep_generation leaves no download behind in
    the never-evicted artifacts directory.
    """
    local = scope.get("local_video")
    source = scope.get("video", "")
    if local and isinstance(source, str) and source.startswith(("http://", "https://")):
        Path(local).unlink(missing_ok=True)


async def _http_ingest(db: Any, board_url: str, max_pins: int) -> int:
    """Ingest a board over plain HTTP — no browser, seconds not minutes.

    Measured against the browser path on the same boards: 1-7s vs 1-3 minutes,
    and more complete (the browser under-collected). The 474px variant is downloaded for embedding
    (the cost dial); the original URL is kept for generation.

    Returns:
        Pins stored. Raises on any failure so the caller can fall back to the
        browser — the ladder shape transport.py already uses for images.
    """
    import asyncio as _asyncio
    from datetime import UTC, datetime

    from .database import upsert_board, upsert_pin
    from .http_fetch import fetch_board, pin_id_of
    from .scraper import download_image

    fetched = await fetch_board(board_url, max_pins=max_pins)
    now = datetime.now(UTC).isoformat()
    board_id = await upsert_board(
        db, board_url, fetched.board_url.strip("/").split("/")[-1],
        len(fetched.pins), now,
        source_type="pinterest_http", source_board_id=fetched.board_id,
    )
    semaphore = _asyncio.Semaphore(12)

    async def grab(pin: dict[str, Any]) -> bool:
        embed_url = pin["variants"].get("474x") or pin["image_url"]
        async with semaphore:
            try:
                local, chash, w, h, _size, mime = await download_image(
                    embed_url, str(storage.data_dir())
                )
            except Exception:
                return False
        await upsert_pin(db, board_id, pin["pin_url"], pin["title"], pin["description"],
                         pin["image_url"], local, chash, w, h, mime,
                         source_pin_id=pin_id_of(pin["pin_url"]), last_seen_at=now)
        return True

    stored = sum(await _asyncio.gather(*(grab(p) for p in fetched.pins)))
    await db.commit()
    storage.enforce_image_cache_cap()
    logger.info("HTTP ingest: %d/%d pins stored for %s", stored, len(fetched.pins), board_url)
    return stored


@mcp.tool()
async def index_board(
    board_url: str,
    project: str | None = None,
    max_pins: int = 50,
    force_refresh: bool = False,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Scrape a board if needed, embed every image, and attach it to a project.

    Embeddings are keyed by image content, so re-running costs only the pins
    that are genuinely new — adding three pins to a board of twenty embeds
    three. A known board is not re-read unless ``force_refresh`` is set,
    which reconciles it with the source (``sync_board``); every answer
    carries ``board_freshness`` so a stale board is never silent.

    Args:
        board_url: Pinterest board URL.
        project: Project name to attach the board to. Created if absent.
        max_pins: Cap when the board still needs scraping.
        force_refresh: Re-read the board even though it is already indexed.
    """
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        # Ingest ceiling: every new pin is a download plus a Cohere embed on
        # the server's key, so an unclamped max_pins is an unbounded-spend
        # argument. 500 covers the largest real board measured (204 pins) 2.5x.
        import os as _os

        ingest_cap = int(_os.environ.get("SETWALL_MAX_PINS_PER_INGEST", "500"))
        max_pins = max(1, min(max_pins, ingest_cap))

        from .server import resolve_cached

        account = await resolve_cached(ctx)
        board = await get_board_by_url(db, board_url)
        if (
            board is not None
            and not account.is_owner
            and (board.get("owner_id") or "local-owner") != account.id
        ):
            return _error_response(SetwallError(
                f"{board_url} is already indexed by a different account."
            ))
        scraped = 0
        sync_outcome = None
        if board is not None and force_refresh:
            from . import sync as _sync

            sync_outcome = await _sync.reconcile_board(
                db, board_url, lc=lc, account=account, force=True, limit=max_pins,
                trigger="index_board", embed=False,
            )
            scraped = sync_outcome.pins_added
        elif board is None:
            from .sync import assert_import_budget

            await assert_import_budget(db, account)
            # HTTP first: seconds, no browser. The browser is the fallback
            # for anything the HTTP shape cannot read — same ladder shape the
            # image transport already uses.
            try:
                scraped = await _http_ingest(db, board_url, max_pins)
            except Exception as exc:
                if not account.is_owner:
                    return _error_response(SetwallError(
                        f"Could not read {board_url} over HTTP ({str(exc)[:80]}). "
                        f"The browser fallback is owner-only — check the "
                        f"board is public and retry."
                    ))
                logger.warning(
                    "HTTP ingest failed for %s (%s); falling back to the browser",
                    board_url, str(exc)[:120],
                )
                result = await scrape_board_tool(board_url, max_pins=max_pins, ctx=ctx)
                if result.get("error"):
                    return cast("dict[str, Any]", result)
                scraped = result.get("pin_count", 0)

        # Stamp ownership on whatever ingest path ran; COALESCE in the upsert
        # means a board can never change hands after first claim.
        await db.execute(
            "UPDATE boards SET owner_id = ? WHERE url = ? AND owner_id IS NULL",
            ("local-owner" if account.is_owner else account.id, board_url),
        )
        await db.commit()

        hashes, refs = await _board_hashes(db, board_url, account)
        if not hashes:
            return _error_response(SetwallError(f"No cached images for {board_url}"))

        embedder = _embedder()
        store = VectorStore(db, embedder.model_key, embedder.dimensions)
        await store.init_schema()

        coverage = await store.coverage(hashes)
        missing = list(coverage.missing_hashes)
        quota = None
        embedded = await _embed_metered(
            lc, account, store, missing, refs, kind="refs:index_board"
        )
        if embedded and not account.is_owner:
            quota = await lc["accounts"].entitlement(account.id)
            quota = {"refs_kept": quota["refs_kept"], "refs_cap": quota["refs_cap"]}

        attached = None
        if project:
            projects = ProjectStore(db, account)
            await projects.init_schema()
            p = await projects.create(project)
            p = await projects.add_source(p.slug, SourceType.PINTEREST, board_url)
            attached = p.slug

        from . import sync as _sync

        return {
            "board_url": board_url,
            "project": attached,
            "scraped": scraped,
            "images": len(hashes),
            "newly_embedded": embedded,
            "already_embedded": len(hashes) - len(missing),
            "model": embedder.model_key,
            "board_freshness": _sync.freshness_for(await get_board_by_url(db, board_url)),
            **({"sync": sync_outcome.describe()} if sync_outcome else {}),
            **({"quota": quota} if quota else {}),
        }
    except (SetwallError, GenerationError) as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("index_board failed")
        return _error_response(exc)


@mcp.tool()
async def select_references(
    board_url: str,
    scene: str,
    target_model: str = "fal/seedance_2_5_ref2v",
    k: int | None = None,
    diversity: float = 0.7,
    order: str = "relevance",
    source_video: str | None = None,
    curate: bool = False,
    emit_to: str | None = None,
    project: str | None = None,
    worlds: list[str] | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Choose and order the board images to send for a scene. Spends nothing —
    unless ``curate=True``, which is the one explicit exception.

    Returns exactly what ``generate_video`` would send, with a reason per image,
    so a selection can be inspected or overridden before any provider is called.

    Args:
        board_url: An indexed board.
        scene: What you want to make. Used only to rank images — it is never
            sent as a substitute for them.
        target_model: Registry key; its capacity decides how many images fit.
        k: Override the model's capacity, capped by it.
        diversity: 1.0 is plain top-K; lower values spread the selection.
        order: relevance | anchor_first | diverse_first | as_selected.
        curate: Run three independent vision judges over the selection and
            majority-vote a keep/drop verdict. Costs ~3 vision calls on the
            server's Anthropic key (opt-in for exactly that reason). The
            verdict rides beside the selection; nothing is silently removed.
            Validated on four boards: judges catch same-role duplication,
            scene contradictions and text-leak hazards that appearance
            arithmetic is structurally blind to.
    """
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        account = await resolve_cached(ctx)
        profile = get_registry().get(target_model)
        embedder = _embedder()
        store = VectorStore(db, embedder.model_key, embedder.dimensions)

        hashes, refs = await _board_hashes(db, board_url, account)
        if worlds:
            # A world only ever NARROWS the wall tenancy already allowed —
            # scope_hashes filters the list _board_hashes returned, so a
            # membership row can never widen what an account may read.
            if not project:
                return _error_response(SetwallError(
                    "worlds= needs project= — a world belongs to a project."
                ))
            projects = ProjectStore(db, account)
            await projects.init_schema()
            hashes = await scope_hashes(projects, project, worlds, wall=hashes)
            if not hashes:
                return _error_response(SetwallError(
                    f"No images of {board_url} sit in world(s) {worlds}. "
                    f"Add some with add_to_world, or drop worlds= to rank the whole wall."
                ))
        matrix, found = await store.get_matrix(hashes)
        if matrix.shape[0] == 0:
            return _error_response(
                SetwallError(f"No embeddings for {board_url}. Run index_board first.")
            )

        cached = _QUERY_CACHE.get(embedder.model_key, scene)
        if cached is None:
            cached = await embedder.embed_text(scene)
            _QUERY_CACHE.put(embedder.model_key, scene, cached)

        # Some models shrink their reference budget the moment a source video is
        # attached — Vidu Q2 takes 7 images alone and 4 alongside a plate. The
        # registry has always known this; the pipeline was reading max_images
        # directly and would over-send on the video path.
        ceiling = profile.image_capacity(with_video=bool(source_video))
        capacity = min(k or ceiling, ceiling)
        selection = rank_references(
            cached,
            matrix,
            found,
            k=capacity,
            diversity=diversity,
            order=OrderStrategy(order),
            rng=np.random.default_rng(),
        )

        # Log the serve. This is the one thing that cannot be retrofitted:
        # feedback on a ranked list is position-biased, and correcting for it
        # needs the slot position and sampling state recorded at the moment of
        # serving. Positions are logged 0-based, exactly as ScoredImage reports
        # them — the convention must match record_outcome's or slot-bias
        # correction is silently off by one. record() never raises; a lost log
        # row costs training data, a raised exception costs the user's result.
        relevances = sorted((img.relevance for img in selection.images), reverse=True)
        event_id = await propensity.record(
            db,
            propensity.SelectionEvent(
                account_id=None if account.is_owner else account.id,
                board_url=board_url,
                # Facts, but not at arbitrary size: the scene is caller text
                # logged on every free serve, so an uncapped copy is an
                # unbounded-growth channel. 2000 chars keeps every real
                # directive intact; scene_hash carries exact-match grouping.
                scene=scene[:2000],
                embedder=embedder.model_key,
                dimensions=embedder.dimensions,
                pool_size=selection.pool_size,
                k_requested=k,
                k_resolved=capacity,
                diversity=diversity,
                order_strategy=order,
                model_key=profile.key,
                steered=selection.steered,
                relevance_best=relevances[0] if relevances else None,
                relevance_median=(relevances[len(relevances) // 2] if relevances else None),
                relevance_at_k=relevances[-1] if relevances else None,
                slots=[
                    propensity.ServedSlot(
                        position=img.position,
                        content_hash=img.content_hash,
                        relevance=img.relevance,
                        novelty=img.novelty,
                        reputation=img.reputation or None,
                    )
                    for img in selection.images
                ],
            ),
        )

        curation_verdict = None
        if curate:
            # The one paid exception to free selection: a token account spends
            # 1 credit BEFORE the judges run — refusal must precede the spend.
            if not account.is_owner:
                await lc["accounts"].spend_credits(account.id, 1, kind="curation")
            served = [img.content_hash for img in selection.images if img.content_hash in refs]
            try:
                verdict = await curation.curate(
                    await llm_client_for(ctx),
                    scene,
                    served,
                    [refs[h].local_path or "" for h in served],
                )
            except Exception:
                if not account.is_owner:
                    await lc["accounts"].refund_credits(account.id, 1, kind="refund:curation")
                raise
            curation_verdict = verdict.describe()

        from . import sync as _sync

        response: dict[str, Any] = {
            "scene": scene,
            "model": profile.key,
            "capacity": profile.max_images,
            "event_id": event_id,
            "curation": curation_verdict,
            "board_freshness": _sync.freshness_for(await get_board_by_url(db, board_url)),
            "selection": selection.describe(),
            "images": [
                {
                    "position": img.position,
                    "url": refs[img.content_hash].public_url,
                    "local_path": refs[img.content_hash].local_path,
                    "why": img.reason,
                }
                for img in selection.images
                if img.content_hash in refs
            ],
        }
        # Order is the instruction, and nothing surfaced it before. Both calls
        # are local arithmetic over the payload just built — free, like every
        # other deterministic step.
        response["order_explained"] = explain_order(response)
        if emit_to:
            try:
                response["emission"] = preview_emission(response, emit_to)
            except UnknownDestinationError as exc:
                return _error_response(SetwallError(str(exc)))
        return response
    except (SetwallError, GenerationError) as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("select_references failed")
        return _error_response(exc)


@mcp.tool()
async def generate_video(
    board_url: str,
    scene: str,
    model: str = "fal/seedance_2_5_ref2v",
    source_video: str | None = None,
    duration_s: float | None = None,
    aspect: str | None = None,
    diversity: float = 0.7,
    order: str = "relevance",
    seed: int | None = None,
    dry_run: bool = False,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Select references from a board and generate a video from them.

    Billed to your own provider key. Aspect and duration are unset by default,
    meaning the model's own defaults apply — nothing here assumes 16:9 or five
    seconds.

    Args:
        board_url: An indexed board.
        scene: The shot to make. Ranks images and steers motion.
        model: Registry key of the video model.
        source_video: Footage to restyle, as an https URL or a local path.
            Supplying it turns this into video-to-video steered by the board —
            the use case this product exists for. Without it, a restyling model
            has nothing to restyle and will say so.
        duration_s: Output length, or None for the model's default.
        aspect: Output shape in any form ("1:1", "square", "1920:1080").
        diversity: Selection spread, 0 to 1.
        order: How references are sequenced.
        seed: Deterministic seed where supported.
        dry_run: Resolve everything and report what would be sent, without
            calling the provider or spending anything.
    """
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    managed = None
    try:
        account = await resolve_cached(ctx)
        profile = get_registry().get(model)
        # Image-output profiles (gen4_image, gpt_image_2, nano_banana_pro_edit)
        # ride the same core: references in, one output URL out. The ledger
        # records the model, so a still is a first-class result here, not a
        # refusal — board→picture is a primary use case.
        if not (
            profile.supports(Capability.IMAGE_TO_VIDEO)
            or profile.supports(Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS)
            or profile.supports(Capability.TEXT_TO_IMAGE)
            or profile.supports(Capability.IMAGE_TO_IMAGE)
            or profile.supports(Capability.MULTI_IMAGE_FUSION)
        ):
            return _error_response(
                SetwallError(f"{model} does not generate from image references")
            )
        # BYO-key FIRST — before selection, transport, or any upload, so no
        # reference upload runs on the operator's provider key for an account
        # without its own. The one exception is the managed
        # allowance (managed.py): a token account with no key for THIS
        # provider may put a few cheap, priced first renders on the operator's
        # key, recovered in credits at cost. Off unless SETWALL_MANAGED_RENDERS
        # is set, and then decided at this same gate so a refusal still
        # precedes every upload, and the credits are SPENT here too — before
        # any upload rides the operator's key — so an account that cannot pay
        # never costs the operator a byte. A stored key wins.
        if not account.is_owner and profile.provider not in account.provider_keys:
            policy = active_policy()
            # With the allowance off the ledger read would only feed a count
            # nobody compares against; the refusal is the same either way.
            used = (
                await count_managed_renders(lc["accounts"], account.id)
                if policy.renders_per_account
                else 0
            )
            decision = managed_eligible(
                account, profile, policy,
                duration_s=duration_s, renders_used=used,
            )
            if not decision.managed:
                return _error_response(SetwallError(decision.reason))
            managed = decision
            duration_s = decision.duration_s  # what was priced is what is sent

        chosen = await select_references(
            board_url, scene, target_model=model, diversity=diversity, order=order,
            source_video=source_video, ctx=ctx,
        )
        if chosen.get("error"):
            return cast("dict[str, Any]", chosen)

        _, refs = await _board_hashes(db, board_url, account)
        ordered = [
            refs[h]
            for h in (i["content_hash"] for i in chosen["selection"]["images"])
            if h in refs
        ]

        board = await get_board_by_url(db, board_url)
        result = await generate_from_refs(
            db, account, profile, ordered, scene,
            source_video=source_video, duration_s=duration_s, aspect=aspect, seed=seed,
            dry_run=dry_run, flight_key=(account.id, board_url, scene, model, source_video),
            board_id=board["id"] if board else None,
            managed=managed, accounts=lc["accounts"],
        )
        if result.get("dry_run"):
            return {**result, "selection": chosen}
        if result.get("error"):
            return result
        return {**result, "selection": chosen["selection"]}
    except (SetwallError, GenerationError) as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("generate_video failed")
        return _error_response(exc)


async def generate_from_refs(
    db: Any,
    account: Any,
    profile: Any,
    ordered: list[ImageRef],
    scene: str,
    *,
    source_video: str | None = None,
    duration_s: float | None = None,
    aspect: str | None = None,
    seed: int | None = None,
    dry_run: bool = False,
    flight_key: tuple[Any, ...] | None = None,
    board_id: int | None = None,
    ledger_kind: str = "generation",
    ledger_extra: dict[str, Any] | None = None,
    managed: Any | None = None,
    accounts: Any | None = None,
) -> dict[str, Any]:
    """Route one generation from already-ordered references, on the caller's key.

    The shared core of ``generate_video`` (board → selection → here) and the
    edit pipeline (cut frames → here): params negotiated per profile, the
    transport ladder on the caller's key, in-flight de-duplication,
    narrowing then provider fallback on refusal, the generation ledger row
    that names the model that actually ran, and the provenance receipt.

    ``managed`` is a priced ``ManagedDecision`` (managed.py): the one case a
    render rides the operator's key, recovered in credits at cost from
    ``accounts`` (the account store). The credits are spent immediately
    before the only step that costs the operator anything, refunded when the
    render does not succeed, and never rerouted — a priced decision runs on
    the profile it priced.
    """
    params = GenParams.of(aspect=aspect, duration_s=duration_s, seed=seed)
    resolved = resolve_params(profile, params)
    packed = pack_for_model(ordered, profile, policy=OverflowPolicy.TRUNCATE)

    # The resolver carries the CALLER's key: provider-side uploads (the
    # transport ladder's last rung) must bill the account rendering, not
    # the operator. Owner falls through to the env inside the adapter.
    def _caller_key(provider: str) -> str | None:
        return cast("str | None", account.provider_keys.get(provider))

    resolver = TransportResolver(api_key_provider=_caller_key)
    wire = await resolver.resolve_many(packed.images, profile)

    # "video_to_video" is only claimed when the footage can actually reach
    # the wire — a profile with no video field doing i2v while the preview
    # says v2v is the silent-discard lie this preview exists to prevent.
    restyling = (
        profile.supports(Capability.VIDEO_TO_VIDEO_WITH_IMAGE_REFS)
        and profile.video_arg is not None
    )
    payload_preview = {
        "model": profile.key,
        "references": len(wire),
        "transport": sorted({w.via for w in wire}),
        "substitutions": resolved.substitutions,
        "mode": (
            "video_to_video" if restyling and source_video
            else "image_to_video" if profile.supports(Capability.IMAGE_TO_VIDEO)
            or profile.supports(Capability.MULTI_IMAGE_TO_VIDEO)
            else "image"
        ),
        "source_video": source_video,
        "estimated_cost_usd": profile.estimate_cost_usd(resolved.duration.value),
    }
    if dry_run:
        return {
            "dry_run": True, "would_send": payload_preview,
            "managed": managed.describe() if managed else None,
        }

    # The account is part of what makes two calls "the same video": two
    # tenants restyling the same public board with the same scene are two
    # renders on two wallets, not a duplicate.
    key = flight_key or (account.id, scene, profile.key, source_video)
    if key in _IN_FLIGHT:
        return _error_response(
            SetwallError(
                "This exact generation (same board, scene, model and source "
                "video) is already rendering. A duplicate call would bill "
                "twice for one video — if the first call timed out on your "
                "side, the render is still finishing; wait rather than retry."
            )
        )

    adapters: dict[str, Any] = {
        "fal": FalAdapter, "runway": RunwayAdapter, "higgsfield": HiggsfieldAdapter,
    }
    if profile.provider not in adapters:
        return _error_response(
            SetwallError(
                f"No adapter wired for provider {profile.provider!r} yet. "
                f"Wired today: {', '.join(sorted(adapters))}. "
                f"Use one of those, or run with dry_run=true."
            )
        )

    async def _call(active_profile: Any, subset: list[ImageRef]) -> Any:
        # Generation on the CALLER's key, structurally: a token account's
        # stored provider key rides the adapter; absent one, the adapter's
        # own missing-key error names where to get one. Only the owner
        # falls through to the process env — and a managed render, which
        # was priced for exactly that and paid for in credits below.
        byo = account.provider_keys.get(active_profile.provider)
        if byo is None and not account.is_owner and managed is None:
            raise SetwallError(
                f"No {active_profile.provider} key on this account. Generation "
                f"always runs on your own key — store one with "
                f"store_provider_key('{active_profile.provider}', ...)."
            )
        active = adapters[active_profile.provider](api_key=byo)
        sent = await resolver.resolve_many(subset, active_profile)
        # Re-resolved PER PROFILE, never inherited from the primary: a 4:3
        # aspect legal on seedance has no wire value on vidu, and a 12s
        # duration legal on seedance exceeds vidu's 8s ceiling. Resolving
        # once turned a recoverable refusal into a mid-chain crash — each
        # fallback renegotiates against its own declared facts instead.
        active_resolved = resolve_params(active_profile, params)
        return await active.execute(
            active_profile, sent, scene, active_resolved,
            source_video=source_video,
        )

    # A content-policy refusal is recoverable twice over: first by sending
    # fewer references, then by moving to the next profile in the fallback
    # chain. The fallback chain is data on the model profile, and
    # profiles whose provider has no adapter yet are skipped rather than
    # crashed into mid-recovery. When there is footage in hand, a fallback
    # that has no video field is also skipped: rerouting a restyle onto an
    # image-only model would silently discard the plate and still bill —
    # the luma-dream-machine failure, as a routing decision.
    registry = get_registry()
    if managed is not None:
        # No rerouting on a managed render: the fallbacks are unpriced or
        # over the policy ceiling, and a priced decision must run on the
        # profile it priced.
        chain = [profile]
    else:
        chain = [profile] + [
            registry.get(key)
            for key in profile.fallbacks
            if registry.get(key).provider in adapters
            and (source_video is None or registry.get(key).video_arg is not None)
        ]
    # (store, decision) while credits are spent and not yet settled; None
    # before the spend and again once refunded or delivered.
    charge: tuple[Any, Any] | None = None
    refunded = False
    if managed is not None:
        if accounts is None:
            raise SetwallError("A managed render needs the account store to charge credits.")
        # Spent HERE, after every free refusal and immediately before the
        # only step that costs the operator anything (uploads happen inside
        # _call). Spending any earlier would charge on three free return
        # paths (selection errors, an in-flight duplicate, a missing adapter)
        # and use an allowance slot for a render that never started.
        await accounts.spend_credits(account.id, managed.credits, kind=managed.ledger_kind)
        charge = (accounts, managed)
    _IN_FLIGHT.add(key)
    try:
        job, routing = await generate_with_routing(packed.images, chain, _call)
    except Exception:
        if charge is not None:
            # The render never completed: the credits come back before the
            # error reaches the caller, and only once (cleared first).
            store, decision = charge
            charge = None
            await _refund_managed(store, account, decision)
        raise
    finally:
        _IN_FLIGHT.discard(key)
    if charge is not None and job.state is not JobState.SUCCEEDED:
        # A failed render must not read as a paid one.
        store, decision = charge
        charge = None
        await store.refund_credits(account.id, decision.credits, kind=decision.refund_kind)
        refunded = True

    narrowing = routing.narrowing
    payload_preview["references"] = (
        (narrowing.succeeded_with if narrowing else None) or len(wire)
    )
    payload_preview["model"] = routing.succeeded_with or profile.key

    # THE GENERATION LEDGER. Every completed call — success or billed
    # refusal — is stamped with the model that actually ran and the
    # provider's request id. "Which model made X" must be answered by
    # reading this, never from memory.
    import json as _json

    from .database import insert_asset

    ledger_id = await insert_asset(
        db,
        kind=ledger_kind,
        local_path="",  # not downloaded; keep_generation persists bytes
        duration_seconds=job.duration_s,
        source_model=routing.succeeded_with or profile.key,
        prompt=scene[:2000],
        board_id=board_id,
        metadata_json=_json.dumps({
            "request_id": job.request_id,
            "state": job.state.value,
            "output_url": job.output_url,
            "cost_usd": job.cost_usd,
            "source_video": source_video,
            "substitutions": job.substitutions,
            "managed": managed.describe() if managed else None,
            **(ledger_extra or {}),
        }),
    )
    await db.commit()

    # THE RECEIPT. Which model ran, how many references it saw, whose key
    # paid and at what rate — sourced from the render that just happened and
    # the profile that ran it, never inferred from a sibling. A managed
    # render stamps its credits line on it (and says so when refunded).
    receipt = generation_receipt(
        profile=profile,
        account=account,
        references_sent=int(payload_preview["references"]),
        routing=routing,
        job=job,
    )
    if managed is not None:
        stamp_receipt(receipt, managed, refunded=refunded)

    return {
        "job": job.describe(),
        "ledger_asset_id": ledger_id,
        "sent": payload_preview,
        "routing": routing.describe() if routing.rerouted else None,
        "narrowing": (
            narrowing.describe() if narrowing and narrowing.narrowed else None
        ),
        "managed": managed.describe() if managed else None,
        "receipt": receipt,
        "receipt_text": render_receipt_text(receipt),
    }


@mcp.tool()
async def record_selection_feedback(
    event_id: int,
    kept_positions: list[int],
    rejected_positions: list[int] | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Record which served references were kept — the feedback loop's write path.

    ``select_references`` returns an ``event_id`` and 0-based positions; pass
    them back here. Outcomes key on the slot, not the image, because the same
    image kept from slot 1 and slot 12 are different evidence — slot 1 is kept
    more often simply for being first, and the correction for that bias needs
    the position recorded with the judgement.

    Positions not mentioned in either list stay unjudged, which is honest: a
    caller who only looked at the first four references has no opinion on the
    rest, and recording silence as rejection would poison the data.

    Args:
        event_id: From the ``select_references`` response.
        kept_positions: 0-based slots whose references were used.
        rejected_positions: 0-based slots deliberately passed over.
    """
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        account = await resolve_cached(ctx)
        if not account.is_owner:
            row = await db.execute(
                "SELECT account_id FROM selection_events WHERE id = ?", (event_id,)
            )
            owner_row = await row.fetchone()
            # Same error for missing and foreign, so guessable integer ids are
            # not an oracle over other tenants' serves.
            if owner_row is None or owner_row[0] != account.id:
                return _error_response(
                    SetwallError(f"No selection event {event_id} on this account.")
                )
        if event_id <= 0:
            return _error_response(
                SetwallError(
                    "event_id must come from a select_references response; "
                    "0 means that serve was not logged."
                )
            )
        # Outcomes may only land on slots that were actually served: event ids
        # are sequential integers, and an unvalidated write path lets any
        # caller fabricate or overwrite judgements on serves they never saw —
        # poisoning the one dataset that cannot be recollected.
        served = await propensity.served_positions(db, event_id)
        if served is None:
            return _error_response(
                SetwallError(f"No selection event {event_id} exists.")
            )
        kept = list(dict.fromkeys(kept_positions))[:64]
        rejected = list(dict.fromkeys(rejected_positions or []))[:64]
        bogus = [p for p in (*kept, *rejected) if p not in served]
        if bogus:
            return _error_response(
                SetwallError(
                    f"Position(s) {sorted(set(bogus))} were never served for event "
                    f"{event_id}; it served positions 0-{max(served)}."
                )
            )
        recorded = 0
        for position in kept:
            await propensity.record_outcome(db, event_id, position, kept=True)
            recorded += 1
        for position in rejected:
            await propensity.record_outcome(db, event_id, position, kept=False)
            recorded += 1
        return {"event_id": event_id, "outcomes_recorded": recorded}
    except Exception as exc:
        logger.exception("record_selection_feedback failed")
        return _error_response(exc)


@mcp.tool()
async def plan_shots(
    board_url: str,
    shots: list[dict[str, Any]],
    location_depth_m: float,
    location_name: str = "location",
    location_width_m: float | None = None,
    window_side: str | None = None,
    sensor: str = "full_frame",
    lenses_mm: list[float] | None = None,
    supports: list[str] | None = None,
    slider_length_m: float | None = None,
    has_zoom: bool = False,
    refs_per_shot: int = 4,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Turn beats + a location + the kit you actually own into a shot list.

    Each shot gets: the longest lens that fits the room, where to stand in
    metres, what fits across the frame, a support for the move (with the moves
    your kit cannot deliver substituted and *reported*, never silently swapped),
    board references ranked against the beat, and a lighting note **measured**
    from those references' pixels — never an opinion about them.

    Infeasible shots are returned rather than dropped: knowing the establishing
    wide cannot be got in the room you booked is the output, not an error, and
    it is the 7am discovery moved to a desk.

    Args:
        board_url: An indexed board; references and lighting come from it.
        shots: One dict per beat: ``{"beat": str, "size": str, "move": str,
            "travel_m": float}``. ``size`` is establishing|wide|full|cowboy|
            medium|medium_close|close_up|extreme_close (default medium);
            ``move`` is static|pan|tilt|zoom|push_in|pull_back|track|orbit|
            crane|handheld_drift|reveal (default static).
        location_depth_m: Usable camera throw. The number that decides
            everything; pace it out if you have to.
        location_width_m: Room width — catches frames wider than the room.
        window_side: Where daylight comes from; drives shooting order.
        sensor: full_frame|super_35|aps_c|mft|large_format|phone.
        lenses_mm: The kit's actual lenses. Default 24/35/50/85 primes.
        supports: tripod|gimbal|slider|handheld|jib|drone|steadicam.
        slider_length_m: Checked against each move's travel.
        refs_per_shot: Board references per beat (capped at 4 per role —
            measured returns diminish past that).
    """
    from .framing import Sensor, ShotSize
    from .shotplan import (
        Kit,
        Location,
        Move,
        Support,
        appearance_vector,
        lighting_from_references,
        plan_shot,
        render,
    )

    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    # Read by the except handler; declared before ANY raising call so a bad
    # token cannot turn into an UnboundLocalError.
    charged = False
    try:
        if not shots:
            return _error_response(SetwallError("plan_shots needs at least one beat"))

        kit = Kit(
            sensor=Sensor(sensor),
            lenses_mm=tuple(lenses_mm or (24.0, 35.0, 50.0, 85.0)),
            supports=tuple(Support(s) for s in (supports or ["tripod"])),
            slider_length_m=slider_length_m,
            has_zoom=has_zoom,
        )
        location = Location(
            name=location_name, depth_m=location_depth_m,
            width_m=location_width_m, window_side=window_side,
        )

        account = await resolve_cached(ctx)

        embedder = _embedder()
        store = VectorStore(db, embedder.model_key, embedder.dimensions)
        hashes, refs = await _board_hashes(db, board_url, account)
        matrix, found = await store.get_matrix(hashes)
        if matrix.shape[0] == 0:
            return _error_response(
                SetwallError(f"No embeddings for {board_url}. Run index_board first.")
            )
        for _n, _spec in enumerate(shots, 1):
            if not str(_spec.get("beat", "")).strip():
                return _error_response(SetwallError(f"Shot {_n} has no 'beat' text"))

        # Spent only after every free refusal has had its chance, and
        # refunded if the paid work fails. The amount is the price list's.
        if not account.is_owner:
            from .costs import CREDIT_SCHEDULE

            await lc["accounts"].spend_credits(
                account.id, CREDIT_SCHEDULE["plan_shots"], kind="shot_plan"
            )
            charged = True

        planned = []
        for number, spec in enumerate(shots, 1):
            beat = str(spec.get("beat", "")).strip()
            if not beat:
                return _error_response(
                    SetwallError(f"Shot {number} has no 'beat' text")
                )
            query = _QUERY_CACHE.get(embedder.model_key, beat)
            if query is None:
                query = await embedder.embed_text(beat)
                _QUERY_CACHE.put(embedder.model_key, beat, query)

            selection = rank_references(
                query, matrix, found,
                k=min(max(1, refs_per_shot), 4),
                diversity=0.7, order=OrderStrategy.RELEVANCE,
                rng=np.random.default_rng(7),
            )
            chosen = [i.content_hash for i in selection.images if i.content_hash in refs]
            vectors = []
            for content_hash in chosen:
                local = refs[content_hash].local_path
                if local and Path(local).is_file():
                    try:
                        vectors.append(appearance_vector(local))
                    except OSError:
                        continue
            lighting = lighting_from_references(vectors)

            planned.append(plan_shot(
                number, beat,
                ShotSize(str(spec.get("size", "medium"))),
                Move(str(spec.get("move", "static"))),
                kit, location,
                references=[h[:12] for h in chosen],
                lighting=lighting,
                travel_m=float(spec.get("travel_m", 0.0)),
            ))

        gettable = sum(1 for s in planned if s.gettable)
        return {
            "board_url": board_url,
            "location": location.name,
            "shots": [s.describe() for s in planned],
            "gettable": gettable,
            "flagged": len(planned) - gettable,
            "shot_list": render(planned, location, kit),
        }
    except (SetwallError, GenerationError) as exc:
        if charged:
            await lc["accounts"].refund_credits(account.id, 5, kind="refund:shot_plan")
        return _error_response(exc)
    except ValueError as exc:
        # A size/move/sensor/support outside the vocabulary — name the options.
        return _error_response(SetwallError(str(exc)))
    except Exception as exc:
        logger.exception("plan_shots failed")
        return _error_response(exc)


def _project_source_type(source: Any, ref: str) -> SourceType:
    """What a project records about where a source's images came from."""
    if getattr(source, "local_paths", False):
        return SourceType.UPLOAD if ref.startswith("upload:") else SourceType.FOLDER
    return SourceType.URL


async def _resolve_local_ref(db: Any, ref: str, account: Any) -> str:
    """Turn ``upload:<asset_id>`` into the uploaded file's URI, scoped to the
    account; refuse a token account's bare local path (the server's disk is
    not theirs — ``/api/v1/upload`` is the door)."""
    from . import serving
    from .database import get_asset as db_get_asset

    if ref.startswith("upload:"):
        try:
            asset_id = int(ref.split(":", 1)[1])
        except ValueError:
            raise SetwallError(f"{ref} is not an upload reference (upload:<asset_id>).") from None
        row = await db_get_asset(db, asset_id)
        if row is None or not serving.asset_visible(row, account):
            raise SetwallError(f"No upload {asset_id} on this account.")
        if row.get("kind") != "upload":
            raise SetwallError(f"Asset {asset_id} is a {row.get('kind')}, not an upload.")
        path = Path(str(row.get("local_path") or ""))
        if not path.is_file():
            raise SetwallError(f"Upload {asset_id} has no file on disk any more; re-upload it.")
        if path.suffix.lower() != ".zip":
            raise SetwallError(
                f"Upload {asset_id} is {path.suffix or 'not'} a zip; index_source takes a "
                f"platform export archive."
            )
        return path.as_uri()
    if not account.is_owner:
        raise SetwallError(
            "A local path is only readable on the owner's machine. Upload the export "
            "with POST /api/v1/upload (X-Filename: export.zip) and pass "
            "index_source(ref='upload:<asset_id>')."
        )
    return ref


@mcp.tool()
async def index_source(
    ref: str,
    query: str | None = None,
    search_filters: dict[str, Any] | None = None,
    limit: int = 50,
    project: str | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Ingest a non-Pinterest source — Are.na channels, Met and Smithsonian
    collections, or the user's own export archive — into the same store the
    boards live in.

    A search result set becomes a board, its images become pins, and every
    existing tool works over it unchanged: ``select_references`` against a
    museum corpus is the same cosine over the same matrix. That is the point —
    a video is N more rows, and so is the Met.

    The museum collections are *queried*, never enumerated: the Met alone holds
    500k+ objects, so ``query`` + ``search_filters`` narrow by catalogue
    metadata (period, medium, culture) and only the survivors are embedded.
    Their text search is weak on purpose-of-use — treat it as a candidate
    filter; the embedding rank you run afterwards is the real retrieval.

    Args:
        ref: Source reference — ``arena:<slug>`` or an are.na URL,
            ``met:<id,id>`` for explicit objects, ``si:<query>`` for
            Smithsonian. For Met *search*, pass ``ref="met:search"`` with
            ``query`` set. An export archive (a Cosmos/Milanote/Savee zip or
            a folder of your own images) is ``upload:<asset_id>`` after
            ``POST /api/v1/upload``, or a local path / ``file://`` URI on
            the owner's machine.
        query: Text query for searchable sources. CC0-filtered server-side
            where the source supports it.
        search_filters: Source-specific filters (Met: dateBegin, dateEnd,
            medium, departmentId...). Unknown filters raise rather than
            silently returning a haystack.
        limit: Images to ingest. Each costs one embed (~$0.001), so this is
            the cost dial.
        project: Attach the result to a project, created if absent.
    """
    from .sources import SearchableSource, get_source

    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        # Same spend ceiling as index_board: the Met costs one HTTP request
        # PER OBJECT resolved, and every kept image is an embed.
        import os as _os

        source_cap = int(_os.environ.get("SETWALL_MAX_PINS_PER_INGEST", "500"))
        limit = max(1, min(limit, source_cap))

        account = await resolve_cached(ctx)
        source = get_source(ref)
        # Foreign-board refusal BEFORE any network or storage spend: without
        # it, account B's pull would graft pins into A's board and A would be
        # charged for them on their next ingest.
        probe_key = f"{source.name}:{query}" if query else ref
        existing = await get_board_by_url(db, probe_key)
        if (
            existing is not None
            and not account.is_owner
            and (existing.get("owner_id") or "local-owner") != account.id
        ):
            return _error_response(SetwallError(
                f"{probe_key} is already indexed by a different account."
            ))
        local_source = bool(getattr(source, "local_paths", False))
        fetch_ref = ref
        if local_source:
            fetch_ref = await _resolve_local_ref(db, ref, account)
        if query is not None:
            if not isinstance(source, SearchableSource):
                return _error_response(SetwallError(
                    f"{source.name} is enumerated, not searched — drop the "
                    f"query and pass the full ref."
                ))
            result = await source.search(query, filters=search_filters, limit=limit)
        else:
            result = await source.fetch(fetch_ref, limit=limit)

        if not result.images:
            return _error_response(SetwallError(
                f"{source.name} returned no usable images for {query or ref!r}. "
                f"Museum text search is strict AND-matching — try fewer words "
                f"and put specificity in search_filters instead."
            ))

        # The result set becomes a board keyed on a stable, re-runnable ref.
        from datetime import UTC, datetime

        from .database import upsert_board, upsert_pin
        from .scraper import download_image

        board_key = f"{source.name}:{query}" if query else ref
        now = datetime.now(UTC).isoformat()
        board_id = await upsert_board(
            db, board_key, board_key, len(result.images), now,
            source_type=str(getattr(source, "board_source_type", source.name)),
            retention=getattr(source, "retention", None),
        )

        import asyncio as _asyncio
        semaphore = _asyncio.Semaphore(8)

        async def grab(image: Any) -> str | None:
            # Embed the small variant where the source offers one (the cost
            # dial); keep the full-resolution URL for generation.
            fetch_url = image.variants.get("small") or image.embed_url()
            async with semaphore:
                try:
                    local, chash, w, h, _sz, mime = await download_image(
                        fetch_url, str(storage.data_dir()), local_ok=local_source
                    )
                except Exception:
                    logger.warning("Could not fetch %s", image.source_id)
                    return None
            await upsert_pin(
                db, board_id, image.page_url or image.source_id,
                image.title, image.description, image.image_url,
                local, chash, w, h, mime, source_pin_id=image.source_id, last_seen_at=now,
            )
            return chash

        # Fetched for the side effect: every image is downloaded and upserted.
        # The hashes are read back from the board below, not from here.
        await _asyncio.gather(*(grab(i) for i in result.images))
        await db.commit()
        storage.enforce_image_cache_cap()

        await db.execute(
            "UPDATE boards SET owner_id = ? WHERE url = ? AND owner_id IS NULL",
            ("local-owner" if account.is_owner else account.id, board_key),
        )
        await db.commit()

        embedder = _embedder()
        store = VectorStore(db, embedder.model_key, embedder.dimensions)
        await store.init_schema()
        hashes, refs = await _board_hashes(db, board_key, account)
        missing = list((await store.coverage(hashes)).missing_hashes)
        embedded = await _embed_metered(
            lc, account, store, missing, refs, kind="refs:index_source"
        )

        attached = None
        if project:
            projects = ProjectStore(db, account)
            await projects.init_schema()
            p = await projects.create(project)
            p = await projects.add_source(p.slug, _project_source_type(source, ref), board_key)
            attached = p.slug

        return {
            "source": source.name,
            "board_url": board_key,
            "ownership": result.ownership.value,
            "images": len(hashes),
            "newly_embedded": embedded,
            "project": attached,
            "note": (
                "Query this like any board: select_references(board_url="
                f"{board_key!r}, scene=...). The museum's own search was only "
                "the candidate filter; your embedding rank is the retrieval."
            ),
        }
    except (SetwallError, GenerationError) as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("index_source failed")
        return _error_response(exc)


@mcp.tool()
async def storage_report(ctx: Context = None) -> dict[str, Any]:  # type: ignore[assignment,type-arg]
    """Where the bytes are, what is capped, and what is safe to delete.

    Two kinds of disk use, deliberately separated: the image cache (every file
    re-fetchable from its pin's URL, evicted automatically past
    SETWALL_IMAGE_CACHE_MB) and generated artifacts (provider URLs expire
    within days, so those bytes may be the only copy — never auto-deleted).
    """
    try:
        from .server import require_owner

        await require_owner(ctx)
        return storage.storage_snapshot()
    except Exception as exc:
        logger.exception("storage_report failed")
        return _error_response(exc)


@mcp.tool()
async def keep_generation(
    video: str,
    board_url: str,
    title: str | None = None,
    max_frames: int = 8,
    keep_video: bool = True,
    model_key: str | None = None,
    request_id: str | None = None,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Fold a generated video back into the store as rankable reference images.

    Provider output URLs expire within days (Runway documents one to two), so
    a render you like is on a countdown the moment it finishes. This tool
    downloads it, extracts shot-aware keyframes, and indexes those frames onto
    a board — from there they are indistinguishable from pins: the same
    embedder, the same ranker, the same reference slots. The next generation
    can be steered by the last one, which is what makes a look iterable
    instead of a slot machine.

    Storage economics are the point of the split: a 5s 720p video is 5-15MB,
    its keyframe set ~500KB. ``keep_video=False`` keeps only the frames —
    the rankable pixels — at roughly 1/20th the bytes.

    Args:
        video: The provider output URL (act before it expires) or a local
            file path.
        board_url: Board key to graft the frames onto. Created if absent, so
            generations can accumulate on their own board (e.g.
            ``generated:night-exteriors-restyles``) or join the source board.
        title: Optional label recorded on each frame's pin.
        max_frames: Keyframe budget for the extraction (default 8).
        keep_video: False discards the video bytes after extraction, keeping
            only the frames.
        model_key: The model that generated this video (from generate_video's
            response) — stamps the ledger so attribution is read, not
            remembered.
        request_id: The provider request id, same purpose.
    """
    import hashlib as _hashlib
    from datetime import UTC, datetime

    from PIL import Image as _Image

    from .database import upsert_board, upsert_pin
    from .generation.asset_store import persist_video_url
    from .video import extract_keyframes

    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        account = await resolve_cached(ctx)
        if keep_video and not account.is_owner:
            ent = await lc["accounts"].entitlement(account.id)
            if not ent["video_keep_allowed"]:
                return _error_response(SetwallError(
                    "Keeping video bytes starts at Studio. keep_video=false keeps "
                    "the rankable keyframes free of that charge - the pixels that "
                    "steer the next render are never priced out of reach."
                ))
        if video.startswith(("http://", "https://")):
            local_video, video_hash, video_bytes = await persist_video_url(
                video, "kickbacks"
            )
        else:
            src = Path(video)
            if not src.is_file():
                raise SetwallError(f"No video at {video}")
            data = src.read_bytes()
            video_hash = _hashlib.sha256(data).hexdigest()
            local_video, video_bytes = str(src), len(data)

        # Keyframes live under the ARTIFACTS root, not the image cache: cache
        # eviction assumes every file is re-fetchable from a URL, and these
        # are not — the video they came from may already be deleted.
        from .generation.asset_store import _generated_root
        from .video import MAX_KEYFRAMES

        # Clamped to the extractor's safety ceiling: an unclamped value defeats
        # the sample-plan trim, and a long video then spawns one ffmpeg per
        # planned sample and embeds every frame on the server's key.
        max_frames = max(1, min(max_frames, MAX_KEYFRAMES))
        frames_dir = _generated_root() / "keyframes" / video_hash[:16]
        analysis = await extract_keyframes(local_video, frames_dir, max_frames=max_frames)
        if not analysis.keyframes:
            raise SetwallError(
                f"No keyframes could be extracted from {video!r} — is it a "
                f"readable video?"
            )

        # Ownership BEFORE any write, so one account can never add frames to
        # another account's board. A board that
        # exists and is foreign refuses here; a new board is claimed below.
        existing_board = await get_board_by_url(db, board_url)
        if (
            existing_board is not None
            and not account.is_owner
            and (existing_board.get("owner_id") or "local-owner") != account.id
        ):
            raise SetwallError(f"{board_url} belongs to a different account.")

        board_id = await upsert_board(
            db, board_url, board_url, len(analysis.keyframes),
            datetime.now(UTC).isoformat(),
            owner_id="local-owner" if account.is_owner else account.id,
        )
        hashes_added: list[str] = []
        for kf in analysis.keyframes:
            frame_bytes = kf.path.read_bytes()
            chash = _hashlib.sha256(frame_bytes).hexdigest()
            with _Image.open(kf.path) as im:
                w, h = im.size
            await upsert_pin(
                db, board_id,
                f"generated://{video_hash[:16]}#t={kf.timestamp_s:.2f}",
                title,
                f"keyframe at {kf.timestamp_s:.2f}s (shot {kf.shot_index})",
                f"generated://{video_hash[:16]}#t={kf.timestamp_s:.2f}",
                str(kf.path), chash, w, h, "image/jpeg",
            )
            hashes_added.append(chash)
        await db.commit()

        embedder = _embedder()
        store = VectorStore(db, embedder.model_key, embedder.dimensions)
        await store.init_schema()
        all_hashes, refs = await _board_hashes(db, board_url, account)
        missing = list((await store.coverage(all_hashes)).missing_hashes)
        # The video-kickback meter, reserved BEFORE the embed: frames count as
        # references, kept bytes add the flat VIDEO_BYTES_SURCHARGE_REFS. An
        # at-cap account is refused before any Cohere spend, and a retry
        # cannot find frames already stored unreserved, because the
        # reservation precedes the store.
        embedded = await _embed_metered(
            lc, account, store, missing, refs,
            kind="refs:keep_generation",
            extra_reserve=(VIDEO_BYTES_SURCHARGE_REFS if keep_video else 0),
        )

        kept_path: str | None = local_video
        if not keep_video and video.startswith(("http://", "https://")):
            # Only bytes THIS call downloaded are discarded; a caller-supplied
            # local file is theirs, not ours to delete.
            Path(local_video).unlink(missing_ok=True)
            kept_path = None

        # Ledger stamp: the kept artifact carries which model made it and the
        # provider request id, when the caller has them — attribution must be
        # readable from the store, never reconstructed from memory.
        import json as _json2

        from .database import insert_asset

        board_row = await get_board_by_url(db, board_url)
        await insert_asset(
            db,
            kind="kickback_video" if kept_path else "kickback_keyframes",
            local_path=kept_path or str(frames_dir),
            duration_seconds=analysis.duration_s,
            source_model=model_key,
            prompt=title,
            board_id=board_row["id"] if board_row else None,
            metadata_json=_json2.dumps({
                "request_id": request_id,
                "source": video if video.startswith(("http://", "https://")) else "local",
                "video_hash": video_hash,
                "frames": len(hashes_added),
            }),
        )
        await db.commit()

        return {
            "board_url": board_url,
            "frames_indexed": len(hashes_added),
            "newly_embedded": embedded,
            "shots_detected": analysis.shot_count,
            "video_kept": kept_path,
            "video_mb": round(video_bytes / (1024 * 1024), 1) if kept_path else 0,
            "frames_mb": round(
                sum(k.path.stat().st_size for k in analysis.keyframes) / (1024 * 1024), 2
            ),
            "note": (
                "These frames now rank like any pin: select_references("
                f"board_url={board_url!r}, scene=...) will weigh them against "
                "the rest of the board, so the next render can build on this one."
            ),
        }
    except (SetwallError, GenerationError) as exc:
        _cleanup_downloaded_video(locals())
        return _error_response(exc)
    except Exception as exc:
        logger.exception("keep_generation failed")
        _cleanup_downloaded_video(locals())
        return _error_response(exc)


@mcp.tool()
async def build_moodboard(
    board_urls: list[str],
    groups: int = 5,
    scene_map: list[str] | None = None,
    identify: bool = True,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Group references across boards into a labeled moodboard + contact sheet.

    Two layers with an honest provenance split. The SUBSTRATE is a fixed
    pattern with zero randomness — hash-ordered medoid neighborhoods over the
    existing embeddings, byte-identical on every re-run with the same images.
    (Deliberately not "clustering into universes": that partition was measured
    absent on this data, silhouette 0.162-0.264, and these neighborhoods claim
    nothing it refuted.) IDENTITY is judgment and says so: a temperature-0
    vision pass names each group, prunes misfits, and — when ``scene_map``
    labels are supplied — maps groups onto the beats of an edit, the
    group-to-clip format already used in production.

    The contact-sheet PNG is the deliverable; group membership is pixels
    (hashes + URLs). Names are for humans and never travel to a generator.

    Args:
        board_urls: One or more indexed boards; references pool across them.
        groups: Neighborhood count, 2-12 (default 5).
        scene_map: Optional scene/beat labels for the identity pass to map
            groups onto (e.g. clip names of an edit).
        identify: Run the LLM identity pass (~one small vision call per
            group on the server's Anthropic key). False = free substrate only.
    """
    from .selection import moodboard as mb

    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        groups = max(mb.MIN_GROUPS, min(groups, mb.MAX_GROUPS))
        if not board_urls:
            return _error_response(SetwallError("Pass at least one board_url."))

        account = await resolve_cached(ctx)
        all_hashes: list[str] = []
        refs: dict[str, Any] = {}
        for url in board_urls:
            hashes, board_refs = await _board_hashes(db, url, account)
            for h in hashes:
                if h not in refs:
                    all_hashes.append(h)
                    refs[h] = board_refs[h]

        embedder = _embedder()
        store = VectorStore(db, embedder.model_key, embedder.dimensions)
        await store.init_schema()
        matrix, present = await store.get_matrix(all_hashes)
        if len(present) < len(all_hashes):
            missing = len(all_hashes) - len(present)
            logger.warning("build_moodboard: %d image(s) lack embeddings; excluded", missing)
        if len(present) < groups:
            return _error_response(
                SetwallError(
                    f"Only {len(present)} embedded image(s) across these boards — "
                    f"run index_board first, or ask for fewer groups."
                )
            )

        built = mb.deterministic_groups(matrix, present, groups)

        paths = {h: refs[h].local_path for h in present if refs[h].local_path}
        llm_calls = 0
        if identify:
            if not account.is_owner:
                await lc["accounts"].spend_credits(account.id, 1, kind="moodboard_identity")
            try:
                llm_calls = await mb.identify_groups(
                    await llm_client_for(ctx), built, paths, scene_map
                )
            except Exception:
                if not account.is_owner:
                    await lc["accounts"].refund_credits(
                        account.id, 1, kind="refund:moodboard_identity"
                    )
                raise

        from .generation.asset_store import _generated_root

        digest = mb.moodboard_digest(present, groups)
        png = mb.render_contact_sheet(
            built, paths, _generated_root() / "moodboards" / f"{digest}.png"
        )

        urls = {h: refs[h].public_url for h in present}
        return {
            "boards": board_urls,
            "images_pooled": len(present),
            "groups": [g.describe(urls) for g in built],
            "contact_sheet": str(png),
            "llm_calls": llm_calls,
            "note": (
                "Membership is a fixed pattern (re-runs are byte-identical for "
                "the same images); names and prunes are temperature-0 judgment, "
                "labeled as such. Feed a group's pixels to generate_video via "
                "select_references on its source board — the names never travel."
            ),
        }
    except (SetwallError, GenerationError) as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("build_moodboard failed")
        return _error_response(exc)


@mcp.tool()
async def account_status(ctx: Context = None) -> dict[str, Any]:  # type: ignore[assignment,type-arg]
    """Who am I, what tier, what's left — the entitlement read, verbatim."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        if account.is_owner:
            return {
                "account": account.email, "tier": "owner",
                "note": "The machine's owner is never metered — caps apply to token accounts.",
            }
        ent = await lc["accounts"].entitlement(account.id)
        return {
            "account": account.email,
            "tier": account.tier,
            "references_kept": ent["refs_kept"],
            "references_cap": ent["refs_cap"],
            "projects_used": ent.get("projects_used", 0),
            "projects_cap": ent.get("projects_cap"),  # None = unlimited
            "seats_used": ent.get("seats_used", 1),
            "seats_cap": ent.get("seats_cap"),  # None = unlimited
            "credits": ent["credits"],
            "video_keep_allowed": ent["video_keep_allowed"],
            "provider_keys_stored": sorted(account.provider_keys),
            "note": "Selection is not metered on any tier; only kept references are.",
        }
    except SetwallError as exc:
        return _error_response(exc)


def sponsor_url_if_unpaid() -> str | None:
    """The sponsor link when this instance sells nothing.

    An instance with no ``STRIPE_SECRET_KEY`` cannot open a checkout; if the
    operator set ``SETWALL_SPONSOR_URL`` (GitHub Sponsors, Polar, Ko-fi)
    ``upgrade_link`` hands that out instead of a configuration error. With
    Stripe configured the paid ladder wins and this returns None.
    """
    import os as _os

    if _os.environ.get("STRIPE_SECRET_KEY"):
        return None
    return _os.environ.get("SETWALL_SPONSOR_URL", "").strip() or None


@mcp.tool()
async def upgrade_link(
    item: str = "setwall_studio_monthly",
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """A checkout link for this account, when this instance sells anything.

    With billing configured (``STRIPE_SECRET_KEY`` set) this returns a
    Stripe Checkout URL for ``item``, one of the catalog's lookup keys
    (``billing.CATALOG``); payment settles through Stripe and the webhook
    moves the entitlement, usually within seconds of checkout completing.
    Without billing configured it returns the operator's sponsor URL if
    ``SETWALL_SPONSOR_URL`` is set, and otherwise an error saying billing
    is not configured.
    """
    from .billing import checkout_url, is_test_mode

    try:
        account = await resolve_cached(ctx)
        if account.is_owner:
            return _error_response(SetwallError(
                "The owner account has nothing to buy. Use create_account to "
                "mint a token account and upgrade that."
            ))
        sponsor = sponsor_url_if_unpaid()
        if sponsor:
            return {
                "sponsor_url": sponsor, "item": item, "mode": "FREE",
                "note": "This instance has no paid tier: every account is on "
                        "the free tier. Hosting and embeddings are paid for by "
                        "sponsors; the link is the way to help.",
            }
        url = await checkout_url(account.id, account.email, item)
        return {
            "checkout_url": url, "item": item,
            "mode": "TEST — no real charge" if is_test_mode() else "LIVE",
        }
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def create_account(
    email: str,
    tier: str = "free",
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Mint an account on any tier and its API token. Owner-only; the token shows ONCE.

    Hand the account holder the token; their MCP or REST client sends it as
    ``Authorization: Bearer sw_...`` to this server over HTTP. The
    unauthenticated ``POST /api/v1/accounts`` route is the self-serve path
    and always opens on the free tier; both call
    ``AccountStore.create_account``.
    """
    lc = _get_lifespan_context(ctx)
    try:
        caller = await resolve_cached(ctx)
        if not caller.is_owner:
            return _error_response(SetwallError(
                "Only the owner mints accounts with this tool. "
                "POST /api/v1/accounts is the self-serve path."
            ))
        accounts = lc["accounts"]
        if not accounts.configured:
            return _error_response(SetwallError(
                "Account store not configured — set SUPABASE_URL and "
                "SETWALL_SUPABASE_SERVICE_KEY."
            ))
        account, token = await accounts.create_account(email, tier)
        return {
            "account_id": account.id, "email": account.email, "tier": account.tier,
            "api_token": token,
            "note": "This token is shown ONCE and stored only as a hash. "
                    "Deliver it over a channel you trust.",
        }
    except SetwallError as exc:
        return _error_response(exc)


GENERATION_KEY_PROVIDERS = ("fal", "runway", "higgsfield")
MEDIA_KEY_PROVIDERS = ("elevenlabs",)


@mcp.tool()
async def store_provider_key(
    provider: str,
    api_key: str,
    model: str | None = None,
    base_url: str | None = None,
    make_default: bool = True,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Store YOUR key for a generation, audio, or language-model provider.

    Generation providers (fal, runway, higgsfield — a KEY_ID:KEY_SECRET pair
    from cloud.higgsfield.ai) bill your renders; elevenlabs bills your
    sound effects; a language-model provider (anthropic, openai, google, xai,
    deepseek, qwen, moonshot, zhipu, minimax, openrouter, platform, custom)
    runs curation, moodboard identity, board vision and the agent workflows
    on the model YOU choose. ``model`` pins a model id; ``base_url`` overrides
    the endpoint where the preset allows it (qwen international, minimax,
    custom, platform). The first LLM key stored becomes the default; pass
    ``make_default=False`` to add another without switching.

    Keys are encrypted at rest, sent once over the authenticated channel,
    never logged, never echoed back. Verify with test_provider_key.
    """
    from .llm import LLM_DEFAULT_ROW, LLM_PROVIDERS, encode_stored_key, make_credential

    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        if account.is_owner:
            return _error_response(SetwallError(
                "The owner's keys live in .env — this tool is for token accounts."
            ))
        provider = provider.strip().lower()
        known = (*GENERATION_KEY_PROVIDERS, *MEDIA_KEY_PROVIDERS, *sorted(LLM_PROVIDERS))
        if provider not in known:
            return _error_response(SetwallError(f"Known providers: {', '.join(known)}."))
        if provider in LLM_PROVIDERS:
            cred = make_credential(  # validates model/base_url defaults
                provider, api_key, model=model or "", base_url=base_url or "",
            )
            plaintext = encode_stored_key(cred.api_key, model=cred.model, base_url=cred.base_url)
            await lc["accounts"].set_provider_key(account.id, provider, plaintext)
            if make_default:
                await lc["accounts"].set_provider_key(account.id, LLM_DEFAULT_ROW, provider)
            note = f"Encrypted at rest; model {cred.model}."
        else:
            await lc["accounts"].set_provider_key(account.id, provider, api_key.strip())
            note = "Encrypted at rest; used only for your renders."
        from .server import _ACCOUNT_CACHE

        _ACCOUNT_CACHE.clear()  # next call re-reads keys
        return {"stored": provider, "note": note}
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def llm_providers(ctx: Context = None) -> dict[str, Any]:  # type: ignore[assignment,type-arg]
    """Which language-model providers this server accepts, and which one YOUR
    calls resolve to right now (headers → stored key → server default)."""
    from .llm import LLMError, describe_providers, resolve_credential

    try:
        account = await resolve_cached(ctx)
        request = getattr(getattr(ctx, "request_context", None), "request", None)
        cred = resolve_credential(
            headers=getattr(request, "headers", None), provider_keys=account.provider_keys,
        )
        return {
            "providers": describe_providers(),
            "active": cred.describe() if cred is not None else None,
            "stored": sorted(
                p for p in account.provider_keys if p in set(describe_provider_ids())
            ),
            "override_headers": ["X-LLM-Provider", "X-LLM-Api-Key", "X-LLM-Model",
                                 "X-LLM-Base-Url"],
            "note": "Keys are never returned. 'platform' meters usage in Setwall credits.",
        }
    except (SetwallError, LLMError) as exc:
        return _error_response(exc)


def describe_provider_ids() -> list[str]:
    from .llm import PROVIDERS

    return list(PROVIDERS)


@mcp.tool()
async def test_provider_key(
    provider: str,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Make the cheapest live call a provider allows with YOUR stored key (or
    the X-LLM-* headers) and report the vendor's answer verbatim."""
    from .llm import (
        LLM_PROVIDERS,
        LLMError,
        credential_from_headers,
        decode_stored_key,
        make_credential,
        ping,
    )

    try:
        account = await resolve_cached(ctx)
        provider = provider.strip().lower()
        if provider in LLM_PROVIDERS:
            request = getattr(getattr(ctx, "request_context", None), "request", None)
            cred = credential_from_headers(getattr(request, "headers", None))
            if cred is None or cred.provider != provider:
                raw = account.provider_keys.get(provider)
                if raw is None:
                    return _error_response(LLMError(f"No stored key for {provider!r}."))
                parts = decode_stored_key(raw)
                cred = make_credential(
                    provider, parts["api_key"], model=parts["model"],
                    base_url=parts["base_url"], source="account",
                )
            return {"provider": provider, **(await ping(cred))}
        if provider in MEDIA_KEY_PROVIDERS:
            from .sound import ping_elevenlabs

            key = account.provider_keys.get(provider) or ""
            if not key:
                return _error_response(SetwallError(f"No stored key for {provider!r}."))
            return {"provider": provider, **(await ping_elevenlabs(key))}
        if provider == "higgsfield":
            from .generation.adapters.higgsfield import ping_higgsfield

            key = account.provider_keys.get(provider) or ""
            if not key:
                return _error_response(SetwallError(f"No stored key for {provider!r}."))
            return {"provider": provider, **(await ping_higgsfield(key))}
        if provider in GENERATION_KEY_PROVIDERS:
            return {
                "provider": provider,
                "stored": provider in account.provider_keys,
                "detail": "Generation keys are validated by the first render "
                          "(fal and Runway have no free ping).",
            }
        return _error_response(SetwallError(f"Unknown provider {provider!r}."))
    except (SetwallError, LLMError) as exc:
        return _error_response(exc)


@mcp.tool()
async def contact_sheet(
    selection: dict[str, Any],
    model: str = "",
    date: str = "",
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Draw the selection as a contact sheet — the pixels, in slot order.

    Pass back the payload ``select_references`` returned, verbatim. Nothing is
    re-ranked, no provider is called and no credit is spent: this is the same
    serve, made visible. Slot 1 is drawn large and circled because models
    address references positionally and weight the early slots hardest.

    Args:
        selection: The exact dict ``select_references`` returned.
        model: Target model for the header and slate; defaults to the
            payload's own ``model``.
        date: Slate date, ISO. Defaults to today (UTC) — the renderer never
            reads the clock itself so a re-render can be stamped honestly.

    Returns:
        The path to a self-contained HTML file, plus a ``file://`` URL to open.
    """
    from datetime import UTC, datetime

    from .apps import default_filename, render_contact_sheet
    from .generation.asset_store import _generated_root

    try:
        account = await resolve_cached(ctx)
        images = selection.get("images") or []
        if len(images) > 64 or len(str(selection)) > 256_000:
            # The sheet is written to the never-evicted volume; an unbounded
            # payload from any session is a disk-fill, not a contact sheet.
            return _error_response(SetwallError(
                "That selection is too large for a contact sheet (64 frames max)."
            ))
        stamp = date or datetime.now(UTC).date().isoformat()
        target = model or str(selection.get("model") or "UNSPECIFIED")
        html = render_contact_sheet(selection, model=target, date=stamp)
        out_dir = _generated_root() / "contact_sheets"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{account.id}-{default_filename(selection)}"
        path.write_text(html, encoding="utf-8")
        return {
            "contact_sheet": str(path),
            "open": path.as_uri(),
            "references": len(selection.get("images") or []),
            "model": target,
            "date": stamp,
            "note": (
                "Slot order is the instruction. Frames without a public URL "
                "render as labelled placeholders — a local path is never put "
                "in an img src."
            ),
        }
    except SetwallError as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("contact_sheet failed")
        return _error_response(exc)


async def _refund_managed(accounts: Any, account: Any, managed: Any) -> None:
    """Best-effort refund of a managed render's credits on a failure path.

    Never raises: a refund that fails must not mask the error that caused it,
    and the ledger row it would have written is recoverable from the spend.
    """
    try:
        await accounts.refund_credits(
            account.id, managed.credits, kind=managed.refund_kind
        )
    except Exception:
        logger.exception("managed refund failed for %s", getattr(account, "id", "?"))


def _world_dict(world: Any) -> dict[str, Any]:
    import dataclasses

    if dataclasses.is_dataclass(world) and not isinstance(world, type):
        return dataclasses.asdict(world)
    return dict(world)


@mcp.tool()
async def suggest_worlds(
    board_url: str, k: int = 4, ctx: Context = None  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Propose ``k`` unnamed neighbourhoods of an indexed board's wall.

    Deterministic and free: the same medoid grouping build_moodboard uses, no
    model, no network. Suggestions carry NO name — measured on four real boards
    the embedding geometry does not partition cleanly (silhouette 0.16-0.26),
    so the wall only suggests; a person prunes and names. Nothing is auto-filed.
    """
    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        account = await resolve_cached(ctx)
        embedder = _embedder()
        store = VectorStore(db, embedder.model_key, embedder.dimensions)
        hashes, _refs = await _board_hashes(db, board_url, account)
        matrix, found = await store.get_matrix(hashes)
        if matrix.shape[0] == 0:
            return _error_response(
                SetwallError(f"No embeddings for {board_url}. Run index_board first.")
            )
        suggestions = _suggest_worlds(matrix, found, k)
        return {
            "board_url": board_url,
            "k": k,
            "suggestions": [_world_dict(s) for s in suggestions],
            "note": "Unnamed on purpose. Name the ones that hold with create_world.",
        }
    except SetwallError as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("suggest_worlds failed")
        return _error_response(exc)


@mcp.tool()
async def create_world(
    project: str, name: str, hashes: list[str], ctx: Context = None  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Name a world: an explicit, user-chosen set of references inside a project.

    Membership is stored verbatim; an image may sit in several worlds. Pass the
    world's name to ``select_references(worlds=[...])`` to rank only inside it.
    """
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        projects = ProjectStore(lc["db"], account)
        await projects.init_schema()
        world = await _create_world(projects, project, name, hashes)
        return {"world": _world_dict(world)}
    except SetwallError as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("create_world failed")
        return _error_response(exc)


@mcp.tool()
async def list_worlds(project: str, ctx: Context = None) -> dict[str, Any]:  # type: ignore[assignment,type-arg]
    """The named worlds of a project, with their membership counts."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        projects = ProjectStore(lc["db"], account)
        await projects.init_schema()
        worlds = await _list_worlds(projects, project)
        return {"project": project, "worlds": [_world_dict(w) for w in worlds]}
    except SetwallError as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("list_worlds failed")
        return _error_response(exc)


@mcp.tool()
async def rename_world(
    project: str, name: str, new_name: str, ctx: Context = None  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Rename a world. Membership is untouched; only the label a prompt carries moves."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        projects = ProjectStore(lc["db"], account)
        await projects.init_schema()
        world = await _rename_world(projects, project, name, new_name)
        return {"world": _world_dict(world)}
    except SetwallError as exc:
        return _error_response(exc)
    except Exception as exc:
        logger.exception("rename_world failed")
        return _error_response(exc)
