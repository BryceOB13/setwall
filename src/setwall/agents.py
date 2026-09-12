"""Agent runs: a model with tools doing the prep, on the caller's own key.

Setwall's ``workflows/`` presets are deterministic. This module adds the
other kind — a bounded tool-use loop (``llm.Agent``) that reads the craft
corpus, places edit markers, writes sound-effect prompts, distills new
notes, or drives a web UI — and persists every run as a ``workflow_runs``
row so an MCP client can poll it and answer its approval gates.

Rules:

* A token account runs agents on its OWN language-model key (or the
  ``platform`` gateway, metered in Setwall credits); the owner's key is
  never spent on a stranger's run (``server.llm_client_for``).
* Every provider spend inside a run (renders, ElevenLabs) is the caller's
  key, as everywhere else; an approval gate precedes any batch of spend.
* Steps are facts in ``steps_json``; the run's output is the last step's.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .database import create_workflow_run, get_workflow_run, update_workflow_run
from .exceptions import SetwallError
from .llm import Agent, AgentResult, AgentTool, LLMClient

logger = logging.getLogger(__name__)

APPROVAL_STEP = "approval_required"
RUN_PREFIX = "agent:"
_TASKS: dict[int, asyncio.Task[Any]] = {}


class AgentRunError(SetwallError):
    """A run could not start, or a step failed."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

WorkflowFn = Callable[["RunContext"], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class WorkflowDef:
    name: str
    description: str
    run: WorkflowFn
    requires_llm: bool = True
    owner_only: bool = False
    params: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name, "description": self.description,
            "requires_llm": self.requires_llm, "owner_only": self.owner_only,
            "params": self.params,
        }


WORKFLOWS: dict[str, WorkflowDef] = {}


def register(defn: WorkflowDef) -> WorkflowDef:
    WORKFLOWS[defn.name] = defn
    return defn


# ---------------------------------------------------------------------------
# Run context
# ---------------------------------------------------------------------------


class RunContext:
    """What a workflow function gets: the db, the account, the model, steps."""

    def __init__(
        self, db: Any, account: Any, run_id: int, params: dict[str, Any],
        client: LLMClient | None, *, accounts: Any = None,
    ) -> None:
        self.db = db
        self.account = account
        self.run_id = run_id
        self.params = params
        self.client = client
        self.accounts = accounts
        self.steps: list[dict[str, Any]] = []
        self.asset_ids: list[int] = []
        from .costs import Budget

        tier = None if account.is_owner else getattr(account, "tier", None)
        self.budget = Budget.for_run(params.get("budget_usd"), tier=tier)

    # -- params ---------------------------------------------------------------

    def param(self, key: str, default: Any = None) -> Any:
        value = self.params.get(key)
        return default if value is None else value

    @property
    def has_llm(self) -> bool:
        return self.client is not None

    @property
    def scope(self) -> dict[str, Any]:
        return {"owner_id": self.account.id, "is_owner": self.account.is_owner}

    # -- steps ----------------------------------------------------------------

    async def _persist(self) -> None:
        await update_workflow_run(
            self.db, self.run_id, steps_json=json.dumps(self.steps, default=str),
            asset_ids_json=json.dumps(self.asset_ids),
        )

    @contextlib.asynccontextmanager
    async def step(self, name: str, **inputs: Any) -> AsyncIterator[dict[str, Any]]:
        """Run a named step; the yielded dict is where its output goes."""
        record: dict[str, Any] = {
            "index": len(self.steps), "name": name, "status": "running",
            "started_at": _now(), "input": inputs or None, "output": None, "error": None,
        }
        self.steps.append(record)
        await self._persist()
        try:
            yield record
        except Exception as exc:
            record["status"] = "failed"
            record["error"] = str(exc)[:500]
            record["finished_at"] = _now()
            await self._persist()
            raise
        record["status"] = "succeeded"
        record["finished_at"] = _now()
        await self._persist()

    async def note(self, name: str, output: Any) -> None:
        """A step that is just a fact worth recording."""
        async with self.step(name) as rec:
            rec["output"] = output

    # -- approval gates ---------------------------------------------------------

    async def open_approval(self, reason: str, *, screenshot: str | None = None) -> int:
        record: dict[str, Any] = {
            "index": len(self.steps), "name": APPROVAL_STEP, "status": "running",
            "started_at": _now(), "input": {"reason": reason, "screenshot": screenshot},
            "output": {"decision": None, "note": None}, "error": None,
        }
        self.steps.append(record)
        await self._persist()
        return int(record["index"])

    async def wait_for_approval(
        self, index: int, *, timeout_s: float | None = None, poll_s: float = 1.0
    ) -> str:
        """Block until a human decides (approve_agent_run), the run is cancelled,
        or the timeout passes. Returns approved | denied | timed_out | cancelled."""
        timeout = float(timeout_s or self.param("approval_timeout_s", 600))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            row = await get_workflow_run(self.db, self.run_id)
            if row is None or row.get("status") == "cancelled":
                return "cancelled"
            try:
                steps = json.loads(row.get("steps_json") or "[]")
            except json.JSONDecodeError:
                steps = []
            if index < len(steps):
                decision = (steps[index].get("output") or {}).get("decision")
                if decision in ("approved", "denied"):
                    self.steps[index]["output"] = steps[index]["output"]
                    ok = decision == "approved"
                    self.steps[index]["status"] = "succeeded" if ok else "failed"
                    self.steps[index]["finished_at"] = _now()
                    await self._persist()
                    return str(decision)
            await asyncio.sleep(poll_s)
        self.steps[index]["status"] = "failed"
        self.steps[index]["error"] = "timed out waiting for approval"
        self.steps[index]["finished_at"] = _now()
        await self._persist()
        return "timed_out"

    async def require_approval(self, reason: str, *, screenshot: str | None = None) -> None:
        """Open a gate and raise unless it is approved."""
        index = await self.open_approval(reason, screenshot=screenshot)
        decision = await self.wait_for_approval(index)
        if decision != "approved":
            raise AgentRunError(f"Stopped before spending: approval {decision}.")

    # -- the model --------------------------------------------------------------

    async def run_agent(
        self, prompt: str, tools: list[AgentTool] | None = None, *, system: str = "",
        images: list[bytes] | None = None, max_turns: int | None = None,
    ) -> AgentResult:
        if self.client is None:
            raise AgentRunError(
                "This step needs a language model. Store one with store_provider_key "
                "(or send the X-LLM-* headers) and start the run again."
            )
        self.budget.check()  # stop BEFORE spending once the cap is reached
        agent = Agent(
            self.client, system=system,
            max_turns=int(max_turns or self.param("max_turns", 16)),
        )
        result = await agent.run(prompt, tools, images=images)
        usd = self.budget.charge(
            self.client.model, result.input_tokens, result.output_tokens,
            provider=self.client.credential.provider, label=system[:40],
        )
        async with self.step("model", turns=result.turns) as rec:
            rec["output"] = {
                "model": self.client.credential.label, "turns": result.turns,
                "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                "usd": usd, "budget_remaining_usd": self.budget.remaining_usd,
                "tool_calls": [
                    {"name": c.name, "error": c.is_error} for c in result.tool_calls
                ],
            }
        return result


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


async def create_run(
    db: Any, account: Any, workflow: str, params: dict[str, Any], *, client: LLMClient | None,
) -> int:
    defn = WORKFLOWS.get(workflow)
    if defn is None:
        raise AgentRunError(f"Unknown workflow {workflow!r}. Known: {', '.join(sorted(WORKFLOWS))}")
    if defn.owner_only and not account.is_owner:
        raise AgentRunError(f"{workflow} is owner-only (it writes the shared corpus).")
    if defn.requires_llm and client is None:
        raise AgentRunError(
            f"{workflow} needs a language model: store one with store_provider_key "
            "or send the X-LLM-* headers."
        )
    run_id = await create_workflow_run(
        db, f"{RUN_PREFIX}{workflow}", json.dumps(params, default=str), None, _now()
    )
    if hasattr(db, "execute"):
        with contextlib.suppress(Exception):
            await db.execute(
                "UPDATE workflow_runs SET owner_id = ? WHERE id = ?", (account.id, run_id)
            )
            await db.commit()
    return int(run_id)


async def execute_run(
    db: Any, account: Any, run_id: int, workflow: str, params: dict[str, Any], *,
    client: LLMClient | None, accounts: Any = None,
) -> dict[str, Any]:
    """Run to completion; the row ends succeeded | partial | failed | cancelled."""
    defn = WORKFLOWS[workflow]
    ctx = RunContext(db, account, run_id, params, client, accounts=accounts)
    charged = 0
    if (
        client is not None and client.credential.provider == "platform"
        and not account.is_owner and accounts is not None
    ):
        from .costs import CREDIT_USD, platform_run_credits

        charged = platform_run_credits(workflow)
        await accounts.spend_credits(account.id, charged, kind=f"agent:{workflow}")
        # A platform run may not spend more model dollars than the credits it
        # was charged are worth: the per-run cap is lowered to that amount.
        ctx.budget.lower_to(charged * CREDIT_USD)
        await ctx.note("credits", {"spent": charged, "provider": "platform",
                                   "spend_cap_usd": ctx.budget.cap_usd})
    try:
        output = await defn.run(ctx)
    except asyncio.CancelledError:
        await update_workflow_run(db, run_id, status="cancelled", finished_at=_now())
        raise
    except Exception as exc:
        logger.warning("agent run %d (%s) failed: %s", run_id, workflow, exc)
        status = "partial" if ctx.asset_ids else "failed"
        if ctx.budget.calls:
            ctx.steps.append({
                "index": len(ctx.steps), "name": "budget", "status": "succeeded",
                "started_at": _now(), "finished_at": _now(), "input": None,
                "output": ctx.budget.describe(), "error": None,
            })
        await update_workflow_run(
            db, run_id, status=status, error=str(exc)[:1000], finished_at=_now(),
            steps_json=json.dumps(ctx.steps, default=str),
        )
        if charged and accounts is not None:
            with contextlib.suppress(Exception):
                await accounts.refund_credits(account.id, charged, kind=f"refund:agent:{workflow}")
        return {"run_id": run_id, "status": status, "error": str(exc)[:1000]}
    if ctx.budget.calls:
        await ctx.note("budget", ctx.budget.describe())
    await ctx.note("result", output)
    await update_workflow_run(db, run_id, status="success", finished_at=_now())
    return {"run_id": run_id, "status": "success", "output": output,
            "model_spend": ctx.budget.describe() if ctx.budget.calls else None}


def launch(coro: Awaitable[Any], run_id: int) -> None:
    task: asyncio.Task[Any] = asyncio.get_running_loop().create_task(coro)  # type: ignore[arg-type]
    _TASKS[run_id] = task
    task.add_done_callback(lambda _t: _TASKS.pop(run_id, None))


async def describe_run(db: Any, run_id: int, account: Any) -> dict[str, Any]:
    row = await get_workflow_run(db, run_id)
    if row is None or not str(row.get("preset", "")).startswith(RUN_PREFIX):
        raise AgentRunError(f"Agent run {run_id} not found.")
    if not account.is_owner and row.get("owner_id") not in (None, account.id):
        raise AgentRunError(f"Agent run {run_id} not found on this account.")
    try:
        steps = json.loads(row.get("steps_json") or "[]")
    except json.JSONDecodeError:
        steps = []
    open_gate = next(
        (s for s in steps if s.get("name") == APPROVAL_STEP and s.get("status") == "running"),
        None,
    )
    result = next((s.get("output") for s in reversed(steps) if s.get("name") == "result"), None)
    return {
        "run_id": run_id, "workflow": str(row["preset"])[len(RUN_PREFIX):],
        "status": row["status"], "started_at": row.get("started_at"),
        "finished_at": row.get("finished_at"), "error": row.get("error"),
        "steps": steps, "open_approval": open_gate, "result": result,
    }


async def decide(
    db: Any, run_id: int, account: Any, *, approved: bool, note: str | None
) -> dict[str, Any]:
    """Resolve the run's oldest open approval gate."""
    info = await describe_run(db, run_id, account)
    gate = info["open_approval"]
    if gate is None:
        raise AgentRunError("No open approval on this run.")
    steps = info["steps"]
    gate["output"] = {"decision": "approved" if approved else "denied", "note": note}
    await update_workflow_run(db, run_id, steps_json=json.dumps(steps, default=str))
    return {"run_id": run_id, "step": gate["index"], "decision": gate["output"]["decision"]}


async def cancel(db: Any, run_id: int, account: Any) -> dict[str, Any]:
    await describe_run(db, run_id, account)
    task = _TASKS.get(run_id)
    if task is not None and not task.done():
        task.cancel()
    await update_workflow_run(db, run_id, status="cancelled", finished_at=_now())
    return {"run_id": run_id, "status": "cancelled"}


# ---------------------------------------------------------------------------
# Tools the agents get (bound to a run)
# ---------------------------------------------------------------------------


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def craft_tools(ctx: RunContext) -> list[AgentTool]:
    from .knowledge import craft

    async def notes(inp: dict[str, Any]) -> str:
        await craft.ensure_ready(ctx.db)
        return _dumps(await craft.list_notes(
            ctx.db, provider=inp.get("provider"), category=inp.get("category"),
            query=inp.get("query"), limit=int(inp.get("limit", 12)),
        ))

    async def search(inp: dict[str, Any]) -> str:
        await craft.ensure_ready(ctx.db)
        return _dumps(await craft.search_transcripts(
            ctx.db, str(inp["query"]), topic=inp.get("topic"), limit=int(inp.get("limit", 6))
        ))

    async def read(inp: dict[str, Any]) -> str:
        await craft.ensure_ready(ctx.db)
        doc = await craft.get_transcript(
            ctx.db, int(inp["transcript_id"]), offset=int(inp.get("offset", 0)),
            max_chars=int(inp.get("max_chars", 6000)),
        )
        return _dumps(doc or {"error": "not found"})

    return [
        AgentTool(
            "craft_notes",
            "Distilled prompting principles by provider (runway, kling, seedance, director, "
            "elevenlabs, general…) and category (camera, structure, style, motion, lighting, "
            "audio). provider=director holds film-grammar principles.",
            {"type": "object", "properties": {
                "provider": {"type": "string"}, "category": {"type": "string"},
                "query": {"type": "string"}, "limit": {"type": "integer"}}},
            notes,
        ),
        AgentTool(
            "search_craft",
            "Full-text search the transcript corpus (prompting, sound design, film grammar).",
            {"type": "object", "properties": {"query": {"type": "string"},
                                              "topic": {"type": "string"},
                                              "limit": {"type": "integer"}},
             "required": ["query"]},
            search,
        ),
        AgentTool(
            "read_craft_transcript", "Read a transcript by id (paged).",
            {"type": "object", "properties": {"transcript_id": {"type": "integer"},
                                              "offset": {"type": "integer"},
                                              "max_chars": {"type": "integer"}},
             "required": ["transcript_id"]},
            read,
        ),
    ]


def edit_tools(ctx: RunContext, edit_id: int) -> list[AgentTool]:
    from . import edit as ed

    async def status(inp: dict[str, Any]) -> str:
        d = await ed.get_edit(ctx.db, edit_id, **ctx.scope)
        keys = ("id", "kind", "timestamp_ms", "in_point_ms", "out_point_ms", "prompt", "status")
        return _dumps({
            "duration_ms": d["duration_ms"],
            "cuts": [{k: c[k] for k in ("cut_index", "timestamp_ms", "cut_gap_ms")}
                     for c in d["cuts"]],
            "markers": [{k: m.get(k) for k in keys} for m in d["markers"]],
        })

    async def plan(inp: dict[str, Any]) -> str:
        d = await ed.get_edit(ctx.db, edit_id, **ctx.scope)
        cuts = [ed.Cut(c["cut_index"], c["timestamp_ms"], c["cut_gap_ms"]) for c in d["cuts"]]
        params = ed.PlanParams.of(inp.get("params"))
        return _dumps([c.describe() for c in ed.plan_transitions(
            cuts, params, duration_ms=int(d["duration_ms"])
        )])

    async def add(inp: dict[str, Any]) -> str:
        m = await ed.add_marker(
            ctx.db, edit_id, timestamp_ms=int(inp["timestamp_ms"]),
            kind=str(inp.get("kind", "transition")), in_point_ms=inp.get("in_point_ms"),
            out_point_ms=inp.get("out_point_ms"), prompt=inp.get("prompt"),
            note=inp.get("why"), **ctx.scope,
        )
        return _dumps({k: m[k] for k in ("id", "kind", "timestamp_ms", "in_point_ms",
                                         "out_point_ms")})

    async def move(inp: dict[str, Any]) -> str:
        m = await ed.update_marker(
            ctx.db, edit_id, int(inp["marker_id"]), timestamp_ms=inp.get("timestamp_ms"),
            in_point_ms=inp.get("in_point_ms"), out_point_ms=inp.get("out_point_ms"),
            prompt=inp.get("prompt"), note=inp.get("why"), **ctx.scope,
        )
        return _dumps({k: m[k] for k in ("id", "timestamp_ms", "in_point_ms", "out_point_ms")})

    async def remove(inp: dict[str, Any]) -> str:
        await ed.remove_marker(ctx.db, edit_id, int(inp["marker_id"]), **ctx.scope)
        return _dumps({"removed": int(inp["marker_id"])})

    return [
        AgentTool("edit_status", "Duration, detected cuts (with gaps) and current markers.",
                  {"type": "object", "properties": {}}, status),
        AgentTool("plan_preview", "The density scheduler's proposal (no side effects).",
                  {"type": "object", "properties": {"params": {"type": "object"}}}, plan),
        AgentTool(
            "add_marker",
            "Place a transition (clip bridges the cut) or vfx_treatment (region regenerated). "
            "Give the WHY: the story reason for a move at this cut.",
            {"type": "object", "properties": {
                "timestamp_ms": {"type": "integer"},
                "kind": {"type": "string", "enum": ["transition", "vfx_treatment"]},
                "in_point_ms": {"type": "integer"}, "out_point_ms": {"type": "integer"},
                "prompt": {"type": "string"}, "why": {"type": "string"}},
             "required": ["timestamp_ms"]},
            add,
        ),
        AgentTool("move_marker", "Move/resize a marker or set its prompt.",
                  {"type": "object", "properties": {
                      "marker_id": {"type": "integer"}, "timestamp_ms": {"type": "integer"},
                      "in_point_ms": {"type": "integer"}, "out_point_ms": {"type": "integer"},
                      "prompt": {"type": "string"}, "why": {"type": "string"}},
                   "required": ["marker_id"]}, move),
        AgentTool("remove_marker", "Delete a marker.",
                  {"type": "object", "properties": {"marker_id": {"type": "integer"}},
                   "required": ["marker_id"]}, remove),
    ]


# ---------------------------------------------------------------------------
# Workflows
# ---------------------------------------------------------------------------

EDITOR_SYSTEM = """You are the editor placing generated transitions in a music video.
Decide WHERE a generated move serves the story, using the director principles in
the craft notes (motivate the move by a change in the character's state; cut on
movement; let the frame's geometry state the relationship; hold a shot until the
audience has done the work). Fewer, motivated markers beat many. Respect the brief
and the marker cap. Every marker gets a WHY and a prompt that names ONE motivated
camera move with matched lighting and palette, subject and action first, 20-50
words; specifics belong in the prompt, never in the why. Finish with ONLY a JSON
object: {"markers": [{"marker_id": int, "why": str}], "rationale": str}."""

PROMPT_SYSTEM = """You write prompts for AI video generation. Consult the craft notes
for the target provider and the director principles first, then produce ONE prompt:
subject and action first, one named camera move, lighting direction and colour
temperature, a short style tail, 20-50 words, nothing the provider ignores. Reply
with ONLY JSON: {"prompt_text": str, "notes_used": [str]}."""

SOUND_SYSTEM = """You are a sound designer for AI-generated music-video transitions,
writing prompts for a text-to-sound-effect model. Describe a physical sound (whoosh,
impact, riser, sub boom, tape stop), its shape over time, its texture, sized to the
cut; end with "no music, no melody, no vocals"; under 300 characters. Reply with
ONLY JSON: {"prompt_text": str, "duration_seconds": number}."""

DISTILL_SYSTEM = """You extract reusable craft from transcripts about AI video/image
prompting, sound design and film grammar. For each distinct technique call
save_note once: provider (runway, kling, seedance, midjourney, elevenlabs, director,
general…), category (camera, lighting, structure, style, motion, negative, audio,
workflow, agent), a short technique name, 1-3 sentences of guidance stated as a
transferable principle (what and why — never a single prescribed move, lens, slider
or literal fragment; those go in example_prompt only), an example_prompt if the
transcript implies one, the source video id, and a confidence. Skip promotional content.
2-6 notes per transcript; no duplicates."""


async def _edit_from_params(ctx: RunContext) -> int:
    from . import edit as ed

    edit_id = ctx.param("edit_id")
    if edit_id is not None:
        await ed.get_edit(ctx.db, int(edit_id), **ctx.scope)
        return int(edit_id)
    source = ctx.param("source")
    if not source:
        raise AgentRunError("Give edit_id (an existing edit) or source (a video path/URL).")
    async with ctx.step("register", source=str(source)) as rec:
        e = await ed.register_edit(
            ctx.db, str(source), owner_id=ctx.account.id, name=ctx.param("name"),
            board_url=ctx.param("board_url"),
        )
        rec["output"] = {"edit_id": e["id"], "duration_ms": e["duration_ms"]}
    async with ctx.step("detect_cuts") as rec:
        cuts = await ed.detect_cuts(
            ctx.db, e["id"], threshold=float(ctx.param("cut_threshold", 0.30)), **ctx.scope
        )
        rec["output"] = {"cuts": len(cuts)}
    return int(e["id"])


async def run_auto_edit(ctx: RunContext) -> dict[str, Any]:
    """Source → cuts → editorial pass → (approval) → renders → sound → export."""
    from . import edit as ed
    from .knowledge import craft

    edit_id = await _edit_from_params(ctx)
    detail = await ed.get_edit(ctx.db, edit_id, **ctx.scope)
    max_markers = int(ctx.param("max_markers", 6))
    brief = str(ctx.param("brief", "")).strip()
    provider = str(ctx.param("model", ed.DEFAULT_MODEL)).split("/")[0]

    async with ctx.step("editorial_pass", llm=ctx.has_llm) as rec:
        if ctx.has_llm and not detail["markers"]:
            await craft.ensure_ready(ctx.db)
            notes = await craft.craft_brief(
                ctx.db, provider=provider, categories=("camera", "structure"), limit=8,
            )
            cuts_txt = "\n".join(
                f"- cut {c['cut_index']} at {c['timestamp_ms']} ms, gap {c['cut_gap_ms']} ms"
                for c in detail["cuts"]
            ) or "- (no cuts detected)"
            prompt = (
                f"Edit {edit_id}: {detail['duration_ms']} ms long.\n"
                f"Brief: {brief or '(none)'}\nMarker cap: {max_markers}.\n"
                f"Detected cuts ({len(detail['cuts'])}):\n{cuts_txt}\n\n"
                f"Craft notes:\n{notes}\n\n"
                "Use plan_preview for the density proposal, then place markers with "
                "add_marker (a WHY and a prompt each); move or remove until the set "
                "serves the brief."
            )
            result = await ctx.run_agent(
                prompt, [*craft_tools(ctx), *edit_tools(ctx, edit_id)], system=EDITOR_SYSTEM,
            )
            rec["output"] = result.json_object() or {"rationale": result.text[:500]}
        elif not detail["markers"]:
            cuts = [ed.Cut(c["cut_index"], c["timestamp_ms"], c["cut_gap_ms"])
                    for c in detail["cuts"]]
            params = ed.PlanParams.of({**(ctx.param("plan") or {}), "max_markers": max_markers})
            created = await ed.apply_plan(
                ctx.db, edit_id,
                ed.plan_transitions(cuts, params, duration_ms=int(detail["duration_ms"])),
                **ctx.scope,
            )
            rec["output"] = {
                "rationale": "density scheduler (no language model on this run)",
                "markers": [m["id"] for m in created],
            }
        else:
            rec["output"] = {"rationale": "markers already placed; kept as is"}

    detail = await ed.get_edit(ctx.db, edit_id, **ctx.scope)
    markers = detail["markers"]
    rendered: list[int] = []
    if ctx.param("render", True) and markers:
        model = str(ctx.param("model", ed.DEFAULT_MODEL))
        pending = [m for m in markers if not m.get("clip_path")]
        if pending and ctx.param("approve_spend", True):
            await ctx.require_approval(
                f"Render {len(pending)} clip(s) on {model} using your {provider} key "
                f"(edit {edit_id}). Approve to spend."
            )
        for m in pending:
            async with ctx.step("render", marker_id=m["id"]) as rec:
                out = await ed.render_marker(
                    ctx.db, ctx.account, edit_id, int(m["id"]), model=model,
                    scene=m.get("prompt") or None,
                )
                if out.get("error"):
                    raise AgentRunError(str(out.get("message") or out["error"]))
                rec["output"] = {
                    "clip": out.get("clip_path"), "ledger": out.get("ledger_asset_id"),
                }
                rendered.append(int(m["id"]))
                if out.get("ledger_asset_id"):
                    ctx.asset_ids.append(int(out["ledger_asset_id"]))

    sounds = 0
    if ctx.param("sound", True) and markers:
        sounds = await _sound_pass(ctx, edit_id, markers)

    export: dict[str, Any] | None = None
    if ctx.param("export", True):
        async with ctx.step("export") as rec:
            export = await ed.export_edit(
                ctx.db, edit_id, out_path=ctx.param("out_path"), **ctx.scope
            )
            rec["output"] = {"path": export["path"]}
    return {
        "edit_id": edit_id, "markers": [m["id"] for m in markers], "rendered": rendered,
        "sound_effects": sounds, "export": export["path"] if export else None,
    }


async def _sound_pass(ctx: RunContext, edit_id: int, markers: list[dict[str, Any]]) -> int:
    from . import edit as ed
    from . import sound as snd

    key = snd.elevenlabs_key_for(ctx.account)
    client = snd.ElevenLabsClient(key)
    done = 0
    for m in markers:
        if m.get("sfx_path"):
            continue
        async with ctx.step("sound", marker_id=m["id"]) as rec:
            kind = "transition" if m["kind"] == "transition" else "vfx_treatment"
            region = int(m["out_point_ms"]) - int(m["in_point_ms"])
            prompt = snd.build_sfx_prompt(
                kind, mood=str(ctx.param("mood", "")), era=str(ctx.param("era", "")),
                textures=ctx.param("textures"),
                duration_s=snd.default_sfx_duration(kind, region_ms=region),
            )
            duration = snd.default_sfx_duration(kind, region_ms=region)
            if ctx.has_llm and ctx.param("refine_sound", True):
                res = await ctx.run_agent(
                    f"Marker {m['id']} ({kind}) at {m['timestamp_ms']} ms; region {region} ms. "
                    f"Baseline prompt: {prompt}\nBrief: {ctx.param('brief', '')}",
                    craft_tools(ctx), system=SOUND_SYSTEM, max_turns=6,
                )
                obj = res.json_object() or {}
                prompt = str(obj.get("prompt_text") or prompt)[:400]
                with contextlib.suppress(TypeError, ValueError):
                    duration = snd.clamp_duration(float(obj.get("duration_seconds") or duration))
            data = await client.generate_sound_effect(prompt, duration_seconds=duration)
            asset = await snd.persist_sound(
                ctx.db, data, prompt=prompt, duration_s=duration, owner_id=ctx.account.id,
                workflow_run_id=ctx.run_id, metadata={"edit_id": edit_id, "marker_id": m["id"]},
            )
            await ed.attach_sound(
                ctx.db, edit_id, int(m["id"]), asset_id=int(asset["asset_id"]), **ctx.scope
            )
            ctx.asset_ids.append(int(asset["asset_id"]))
            rec["output"] = {"asset_id": asset["asset_id"], "prompt": prompt}
            done += 1
    return done


async def run_sound_design_pass(ctx: RunContext) -> dict[str, Any]:
    from . import edit as ed

    edit_id = int(ctx.param("edit_id") or 0)
    if not edit_id:
        raise AgentRunError("edit_id is required.")
    detail = await ed.get_edit(ctx.db, edit_id, **ctx.scope)
    n = await _sound_pass(ctx, edit_id, detail["markers"])
    return {"edit_id": edit_id, "sound_effects": n}


async def run_refine_prompt(ctx: RunContext) -> dict[str, Any]:
    from . import edit as ed
    from .knowledge import craft

    provider = str(ctx.param("provider", "runway")).lower()
    baseline = str(ctx.param("baseline", "")).strip()
    edit_id, marker_id = ctx.param("edit_id"), ctx.param("marker_id")
    if edit_id and marker_id:
        m = await ed.get_marker(ctx.db, int(edit_id), int(marker_id))
        baseline = baseline or str(m.get("prompt") or ed.default_scene(m))
    if not baseline:
        raise AgentRunError("Give baseline text or edit_id + marker_id.")
    await craft.ensure_ready(ctx.db)
    notes = await craft.craft_brief(
        ctx.db, provider=provider, categories=("camera", "structure", "style"),
        query=ctx.param("query"), limit=10,
    )
    result = await ctx.run_agent(
        f"Provider: {provider}\nBaseline prompt: {baseline}\nBrief: {ctx.param('brief', '')}\n\n"
        f"Craft notes:\n{notes}",
        craft_tools(ctx), system=PROMPT_SYSTEM, max_turns=8,
    )
    obj = result.json_object() or {}
    text = str(obj.get("prompt_text") or "").strip()
    if not text:
        raise AgentRunError("The model returned no prompt_text.")
    if edit_id and marker_id:
        await ed.update_marker(ctx.db, int(edit_id), int(marker_id), prompt=text, **ctx.scope)
    return {"provider": provider, "prompt_text": text, "notes_used": obj.get("notes_used", [])}


async def run_distill_craft(ctx: RunContext) -> dict[str, Any]:
    """Read transcripts in batches and save principle-level notes (owner-only)."""
    from .knowledge import craft

    await craft.ensure_ready(ctx.db)
    batch = int(ctx.param("batch_size", 3))
    topic = ctx.param("topic")
    query = str(ctx.param("query", "prompt camera transition sound"))
    hits = await craft.search_transcripts(ctx.db, query, topic=topic, limit=batch)
    saved: list[int] = []

    async def save(inp: dict[str, Any]) -> str:
        note_id = await craft.save_note(ctx.db, inp)
        saved.append(note_id)
        return _dumps({"note_id": note_id})

    tools = [*craft_tools(ctx), AgentTool(
        "save_note", "Persist one distilled craft note.",
        {"type": "object", "properties": {
            "provider": {"type": "string"}, "category": {"type": "string"},
            "technique": {"type": "string"}, "guidance": {"type": "string"},
            "example_prompt": {"type": "string"},
            "source_video_ids": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": "number"}},
         "required": ["provider", "category", "technique", "guidance"]}, save,
    )]
    for hit in hits:
        async with ctx.step("distill", transcript_id=hit["id"]) as rec:
            await ctx.run_agent(
                f"Read transcript {hit['id']} ({hit.get('title')}) with read_craft_transcript "
                "and save its distinct techniques.",
                tools, system=DISTILL_SYSTEM, max_turns=12,
            )
            rec["output"] = {"saved_so_far": len(saved)}
    return {"transcripts": [h["id"] for h in hits], "notes_saved": saved}


register(WorkflowDef(
    "auto_edit",
    "From a video (or an existing edit) to a finished cut: cuts, an editorial pass that "
    "places motivated markers with director principles (density scheduler without a model), "
    "an approval gate, renders on your key, sound effects, export.",
    run_auto_edit, requires_llm=False,
    params={"source": "path or https URL", "edit_id": "int", "brief": "str",
            "model": "registry key", "max_markers": 6, "render": True, "sound": True,
            "export": True,
            "approve_spend": True, "approval_timeout_s": 600, "mood": "str", "era": "str"},
))
register(WorkflowDef(
    "sound_design_pass",
    "One ElevenLabs sound effect per marker of an edit, prompts refined from the craft "
    "corpus when a model is available; billed to your ElevenLabs key.",
    run_sound_design_pass, requires_llm=False,
    params={"edit_id": "int", "mood": "str", "era": "str", "refine_sound": True},
))
register(WorkflowDef(
    "refine_prompt",
    "Rewrite a generation prompt for a provider using the craft notes and director "
    "principles; optionally store it on an edit marker.",
    run_refine_prompt,
    params={"provider": "runway|kling|seedance…", "baseline": "str", "brief": "str",
            "edit_id": "int", "marker_id": "int"},
))
register(WorkflowDef(
    "distill_craft",
    "Read transcripts and save new principle-level craft notes (the recipe triage, "
    "automated). Owner-only: it writes the shared corpus.",
    run_distill_craft, owner_only=True,
    params={"batch_size": 3, "topic": "str", "query": "str"},
))


# ---------------------------------------------------------------------------
# MCP tools
# ---------------------------------------------------------------------------

from mcp.server.fastmcp import Context  # noqa: E402, TC002

from .server import (  # noqa: E402
    _error_response,
    _get_lifespan_context,
    llm_client_for,
    mcp,
    resolve_cached,
)


@mcp.tool()
async def list_agent_workflows(ctx: Context = None) -> dict[str, Any]:  # type: ignore[assignment,type-arg]
    """The agent workflows this server can run, with their parameters."""
    try:
        await resolve_cached(ctx)
    except SetwallError as exc:
        return _error_response(exc)
    return {"workflows": [d.describe() for d in WORKFLOWS.values()]}


@mcp.tool()
async def run_agent_workflow(
    workflow: str,
    params: dict[str, Any] | None = None,
    wait: bool = False,
    ctx: Context = None,  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Start an agent run (auto_edit, sound_design_pass, refine_prompt, distill_craft,
    ui_operator). Runs in the background: poll agent_run_status, answer gates with
    approve_agent_run. The model is YOURS: a stored LLM key, the X-LLM-* headers,
    or provider 'platform' metered in credits. ``wait=true`` blocks until done."""
    from .llm import LLMError

    lc = _get_lifespan_context(ctx)
    db = lc["db"]
    try:
        account = await resolve_cached(ctx)
        defn = WORKFLOWS.get(workflow)
        if defn is None:
            raise AgentRunError(
                f"Unknown workflow {workflow!r}. Known: {', '.join(sorted(WORKFLOWS))}"
            )
        client: LLMClient | None
        try:
            client = await llm_client_for(ctx, own_key_required=True)
        except LLMError:
            if defn.requires_llm:
                raise
            client = None
        run_id = await create_run(db, account, workflow, params or {}, client=client)
        coro = execute_run(
            db, account, run_id, workflow, params or {}, client=client, accounts=lc.get("accounts"),
        )
        if wait:
            return await coro
        launch(coro, run_id)
        return {"run_id": run_id, "workflow": workflow, "status": "running",
                "note": "Poll agent_run_status; approve gates with approve_agent_run."}
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def agent_run_status(run_id: int, ctx: Context = None) -> dict[str, Any]:  # type: ignore[assignment,type-arg]
    """Steps, outputs, the open approval gate (if any) and the result of a run."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        return await describe_run(lc["db"], run_id, account)
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def approve_agent_run(
    run_id: int, approved: bool, note: str | None = None, ctx: Context = None  # type: ignore[assignment,type-arg]
) -> dict[str, Any]:
    """Answer a run's open approval gate (before spend, before a UI submit)."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        return await decide(lc["db"], run_id, account, approved=approved, note=note)
    except SetwallError as exc:
        return _error_response(exc)


@mcp.tool()
async def cancel_agent_run(run_id: int, ctx: Context = None) -> dict[str, Any]:  # type: ignore[assignment,type-arg]
    """Cancel a running agent run (an open gate resolves as cancelled)."""
    lc = _get_lifespan_context(ctx)
    try:
        account = await resolve_cached(ctx)
        return await cancel(lc["db"], run_id, account)
    except SetwallError as exc:
        return _error_response(exc)
