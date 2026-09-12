"""The UI operator: an agent that works a generation tool's web app for you.

Many generation tools have no import API. The rows in ``destinations.toml``
record where each tool lives and how it may be driven (``tos_posture``):
``clean`` rows have a documented programmatic path, ``manual_only`` rows have
no import API, ``hostile`` rows are never operated. This module operates the
web app for targets no API covers, and refuses rows marked hostile.

How it works, from the user's side:

1. The first login is theirs, once: a persistent Chromium profile per
   account keeps the cookies; the agent never sees a password.
2. They state a goal, not clicks. Each turn the agent reads a set-of-marks
   snapshot — numbered visible interactive elements plus page text — and
   acts through click / type / press / scroll / goto / wait. Every action
   saves a screenshot the run status exposes.
3. Navigation is fenced to the destination's hosts.
4. Before anything paid or irreversible (submitting a generation, spending
   credits, publishing) the agent must call ``request_approval``; the run
   blocks on ``approve_agent_run``. Every target carries the gate, so on a
   ``manual_only`` destination the agent acts only behind it before any
   submit; a ``hostile`` one is refused before a browser starts. The gate
   is an instruction to the agent plus a blocking tool, not a filter on
   clicks.

Headless Chromium on the server host; ``PLAYWRIGHT_CHROMIUM_EXECUTABLE`` or
``SETWALL_BROWSER_EXECUTABLE`` overrides the binary.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .agents import AgentRunError, RunContext, WorkflowDef, register
from .exceptions import SetwallError
from .llm import AgentTool

logger = logging.getLogger(__name__)

# Where each destination's web UI lives. destinations.toml carries transport
# and posture; these are the start pages a human would open.
UI_HOMES: dict[str, str] = {
    "runway_app": "https://app.runwayml.com",
    "kling_web": "https://app.klingai.com",
    "hailuo_web": "https://hailuoai.video",
    "dreamina_web": "https://dreamina.capcut.com",
    "ltx_studio": "https://app.ltx.studio",
    "midjourney": "https://www.midjourney.com",
    "krea": "https://www.krea.ai",
    "higgsfield_api": "https://higgsfield.ai",
    "adobe_firefly_boards": "https://firefly.adobe.com",
    "openart_mcp": "https://openart.ai",
    "comfyui_local": "http://127.0.0.1:8188",
    "freepik": "https://www.freepik.com",
}

_SNAPSHOT_JS = """
() => {
  const sel = 'a[href], button, input, textarea, select, [role="button"], [role="link"],'
            + ' [role="tab"], [role="menuitem"], [contenteditable="true"]';
  const nodes = Array.from(document.querySelectorAll(sel));
  const out = [];
  let idx = 0;
  for (const el of nodes) {
    const r = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    if (r.width < 2 || r.height < 2) continue;
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    if (r.bottom < 0 || r.top > window.innerHeight * 3) continue;
    el.setAttribute('data-op-index', String(idx));
    const label = el.innerText || el.value || el.getAttribute('aria-label')
      || el.getAttribute('placeholder') || el.getAttribute('title') || '';
    const text = label.trim().replace(/\\s+/g, ' ').slice(0, 80);
    out.push({
      index: idx, tag: el.tagName.toLowerCase(),
      type: el.getAttribute('type') || null,
      role: el.getAttribute('role') || null,
      text,
      href: el.tagName === 'A' ? (el.getAttribute('href') || '').slice(0, 120) : null,
      disabled: !!el.disabled,
    });
    idx += 1;
    if (idx >= 120) break;
  }
  return { url: location.href, title: document.title, elements: out,
           text: (document.body ? document.body.innerText : '')
             .replace(/\\s+/g, ' ').slice(0, 1500) };
}
"""


class OperatorError(SetwallError):
    """A navigation outside the fence, a stale element, or a refused destination."""


@dataclass
class OperatorStep:
    index: int
    action: str
    detail: str
    screenshot: str | None
    url: str

    def describe(self) -> dict[str, Any]:
        return {"index": self.index, "action": self.action, "detail": self.detail,
                "screenshot": self.screenshot, "url": self.url}


@dataclass
class BrowserSession:
    """A Playwright Chromium session with a persistent profile and a host fence."""

    profile_dir: Path
    screenshots_dir: Path
    headless: bool = True
    allowed_hosts: list[str] = field(default_factory=list)
    viewport: tuple[int, int] = (1280, 800)
    executable_path: str | None = None
    _pw: Any = field(default=None, init=False, repr=False)
    _context: Any = field(default=None, init=False, repr=False)
    _page: Any = field(default=None, init=False, repr=False)
    steps: list[OperatorStep] = field(default_factory=list, init=False)

    async def start(self) -> None:
        from playwright.async_api import async_playwright

        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)
        self._pw = await async_playwright().start()
        launch: dict[str, Any] = {
            "headless": self.headless,
            "viewport": {"width": self.viewport[0], "height": self.viewport[1]},
            "args": ["--disable-blink-features=AutomationControlled", "--no-sandbox"],
        }
        exe = (
            self.executable_path
            or os.environ.get("SETWALL_BROWSER_EXECUTABLE")
            or os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
        )
        if exe:
            launch["executable_path"] = exe
        self._context = await self._pw.chromium.launch_persistent_context(
            str(self.profile_dir), **launch
        )
        pages = self._context.pages
        self._page = pages[0] if pages else await self._context.new_page()

    async def stop(self) -> None:
        try:
            if self._context is not None:
                await self._context.close()
        finally:
            if self._pw is not None:
                await self._pw.stop()
            self._context = self._page = self._pw = None

    @property
    def page(self) -> Any:
        if self._page is None:
            raise OperatorError("browser session not started")
        return self._page

    def check_host(self, url: str) -> None:
        if not self.allowed_hosts or url.startswith(("data:", "about:")):
            return
        host = (urlparse(url).hostname or "").lower()
        if not any(host == h or host.endswith("." + h) for h in self.allowed_hosts):
            raise OperatorError(
                f"navigation to {host!r} is outside the allowed hosts {self.allowed_hosts}"
            )

    async def _record(self, action: str, detail: str) -> OperatorStep:
        index = len(self.steps)
        path = self.screenshots_dir / f"step_{index:03d}.png"
        shot: str | None
        try:
            await self.page.screenshot(path=str(path), full_page=False)
            shot = str(path)
        except Exception as exc:  # screenshots are best-effort
            logger.debug("screenshot failed: %s", exc)
            shot = None
        step = OperatorStep(index, action, detail, shot, self.page.url)
        self.steps.append(step)
        return step

    async def snapshot(self) -> dict[str, Any]:
        return dict(await self.page.evaluate(_SNAPSHOT_JS))

    async def goto(self, url: str) -> dict[str, Any]:
        self.check_host(url)
        await self.page.goto(url, wait_until="domcontentloaded")
        await self._record("goto", url)
        return await self.snapshot()

    async def click(self, index: int) -> dict[str, Any]:
        locator = self.page.locator(f'[data-op-index="{index}"]')
        if await locator.count() == 0:
            raise OperatorError(f"element {index} not found; take a new snapshot")
        await locator.first.click(timeout=10_000)
        await self.page.wait_for_timeout(300)
        self.check_host(self.page.url)
        await self._record("click", f"#{index}")
        return await self.snapshot()

    async def type(self, index: int, text: str, *, submit: bool = False) -> dict[str, Any]:
        locator = self.page.locator(f'[data-op-index="{index}"]')
        if await locator.count() == 0:
            raise OperatorError(f"element {index} not found; take a new snapshot")
        await locator.first.fill(text, timeout=10_000)
        if submit:
            await locator.first.press("Enter")
            await self.page.wait_for_timeout(300)
        await self._record("type", f"#{index} <- {text[:60]!r}{' + Enter' if submit else ''}")
        return await self.snapshot()

    async def press(self, key: str) -> dict[str, Any]:
        await self.page.keyboard.press(key)
        await self._record("press", key)
        return await self.snapshot()

    async def scroll(self, delta_y: int) -> dict[str, Any]:
        await self.page.mouse.wheel(0, int(delta_y))
        await self.page.wait_for_timeout(200)
        await self._record("scroll", str(delta_y))
        return await self.snapshot()

    async def wait(self, ms: int) -> dict[str, Any]:
        await self.page.wait_for_timeout(max(0, min(int(ms), 30_000)))
        await self._record("wait", f"{ms}ms")
        return await self.snapshot()


def format_snapshot(snapshot: dict[str, Any]) -> str:
    lines = [f"URL: {snapshot.get('url')}", f"TITLE: {snapshot.get('title')}", "ELEMENTS:"]
    for e in snapshot.get("elements", []):
        bits = [f"[{e['index']}] <{e['tag']}"]
        if e.get("type"):
            bits.append(f"type={e['type']}")
        if e.get("role"):
            bits.append(f"role={e['role']}")
        if e.get("disabled"):
            bits.append("disabled")
        label = f"> {e.get('text') or ''}"
        if e.get("href"):
            label += f" -> {e['href']}"
        lines.append(" ".join(bits) + label)
    text = snapshot.get("text") or ""
    if text:
        lines.append("PAGE TEXT: " + text[:800])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Destinations → what the operator is allowed to do
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    key: str | None
    start_url: str
    allowed_hosts: tuple[str, ...]
    approval_before_submit: bool
    posture: str

    def describe(self) -> dict[str, Any]:
        return {
            "destination": self.key, "start_url": self.start_url,
            "allowed_hosts": list(self.allowed_hosts),
            "approval_before_submit": self.approval_before_submit, "tos_posture": self.posture,
        }


def resolve_target(destination: str | None, start_url: str | None) -> Target:
    """Turn a destination key (destinations.toml) or a URL into an operating target."""
    posture, approval = "unknown", True
    key = (destination or "").strip().lower() or None
    url = (start_url or "").strip()
    if key:
        from .knowledge import get_knowledge

        raw = get_knowledge().destinations
        rows = dict(raw) if isinstance(raw, dict) else {d.key: d for d in raw}
        dest = rows.get(key)
        if dest is None:
            raise OperatorError(f"Unknown destination {key!r}. Known: {', '.join(sorted(rows))}")
        posture = dest.tos_posture.value
        if posture == "hostile":
            raise OperatorError(
                f"{dest.title} is a never-operate destination ({dest.notes[:120]}). "
                "Not operating it."
            )
        if dest.retired:
            raise OperatorError(f"{dest.title} is retired: {dest.retired_note}")
        url = url or UI_HOMES.get(key, "")
        if not url and dest.endpoint_template and dest.endpoint_template.startswith("http"):
            url = dest.endpoint_template
        approval = True  # every destination gates a submit
    if not url:
        raise OperatorError("Give a destination key or a start_url.")
    if url.startswith(("data:", "about:")):  # local test pages: nothing to fence
        return Target(key, url, (), approval, posture)
    host = (urlparse(url).hostname or "").lower()
    if not host:
        raise OperatorError(f"start_url {url!r} has no host.")
    parts = host.split(".")
    base = ".".join(parts[-2:]) if len(parts) >= 2 and not host.replace(".", "").isdigit() else host
    return Target(key, url, (host, base) if base != host else (host,), approval, posture)


# ---------------------------------------------------------------------------
# Tools bound to a session
# ---------------------------------------------------------------------------


def browser_tools(session: BrowserSession, ctx: RunContext, target: Target) -> list[AgentTool]:
    async def snapshot_tool(inp: dict[str, Any]) -> str:
        return format_snapshot(await session.snapshot())

    async def goto_tool(inp: dict[str, Any]) -> str:
        return format_snapshot(await session.goto(str(inp["url"])))

    async def click_tool(inp: dict[str, Any]) -> str:
        return format_snapshot(await session.click(int(inp["index"])))

    async def type_tool(inp: dict[str, Any]) -> str:
        return format_snapshot(await session.type(
            int(inp["index"]), str(inp.get("text", "")), submit=bool(inp.get("submit", False))
        ))

    async def press_tool(inp: dict[str, Any]) -> str:
        return format_snapshot(await session.press(str(inp["key"])))

    async def scroll_tool(inp: dict[str, Any]) -> str:
        return format_snapshot(await session.scroll(int(inp.get("delta_y", 600))))

    async def wait_tool(inp: dict[str, Any]) -> str:
        return format_snapshot(await session.wait(int(inp.get("ms", 1500))))

    async def approval_tool(inp: dict[str, Any]) -> str:
        reason = str(inp.get("reason", "The next action needs your approval."))
        step = await session._record("approval_required", reason)
        index = await ctx.open_approval(reason, screenshot=step.screenshot)
        decision = await ctx.wait_for_approval(index)
        return json.dumps({"decision": decision})

    idx = {"type": "object", "properties": {"index": {"type": "integer"}}, "required": ["index"]}
    return [
        AgentTool("browser_snapshot",
                  "Re-read the page: numbered interactive elements and visible text.",
                  {"type": "object", "properties": {}}, snapshot_tool),
        AgentTool("browser_goto", f"Navigate (allowed hosts: {', '.join(target.allowed_hosts)}).",
                  {"type": "object", "properties": {"url": {"type": "string"}},
                   "required": ["url"]}, goto_tool),
        AgentTool("browser_click", "Click the element with this index from the last snapshot.",
                  idx, click_tool),
        AgentTool("browser_type", "Fill an input/textarea by index; submit=true presses Enter.",
                  {"type": "object", "properties": {
                      "index": {"type": "integer"}, "text": {"type": "string"},
                      "submit": {"type": "boolean"}}, "required": ["index", "text"]}, type_tool),
        AgentTool("browser_press", "Press a key (Enter, Escape, Tab, ArrowDown…).",
                  {"type": "object", "properties": {"key": {"type": "string"}},
                   "required": ["key"]}, press_tool),
        AgentTool("browser_scroll", "Scroll vertically by delta_y pixels (negative = up).",
                  {"type": "object", "properties": {"delta_y": {"type": "integer"}}}, scroll_tool),
        AgentTool("browser_wait", "Wait for the page to settle (ms, max 30000).",
                  {"type": "object", "properties": {"ms": {"type": "integer"}}}, wait_tool),
        AgentTool("request_approval",
                  "Pause for the human before anything paid or irreversible (submitting a "
                  "generation, spending credits, publishing). Returns approved | denied | "
                  "timed_out | cancelled. Mandatory before any submit on this destination."
                  if target.approval_before_submit else
                  "Pause for the human before anything paid or irreversible.",
                  {"type": "object", "properties": {"reason": {"type": "string"}},
                   "required": ["reason"]}, approval_tool),
    ]


OPERATOR_SYSTEM = """You operate a web application through a browser on behalf of a
person who is logged in. Work toward the goal with the browser tools: take a
snapshot, act on numbered elements, re-snapshot after each action. Never enter
passwords or payment details; if a login or CAPTCHA blocks you, stop and say so.
Before ANY action that spends credits, submits a generation, publishes, or cannot
be undone, call request_approval and obey the decision. Stay on the allowed hosts.
Stop after max_steps actions. Finish with ONLY a JSON object:
{"status": "done" | "blocked" | "partial", "summary": str, "artifacts": [str]}."""


async def run_ui_operator(ctx: RunContext) -> dict[str, Any]:
    goal = str(ctx.param("goal", "")).strip()
    if not goal:
        raise AgentRunError("goal is required (what to accomplish, in plain language).")
    target = resolve_target(ctx.param("destination"), ctx.param("start_url"))
    profile = str(ctx.param("profile", "default"))
    root = Path(os.environ.get("SETWALL_DATA_DIR", "./data"))
    session = BrowserSession(
        profile_dir=root / "browser_profiles" / str(ctx.account.id) / profile,
        screenshots_dir=root / "operator" / str(ctx.run_id),
        headless=bool(ctx.param("headless", True)),
        allowed_hosts=[*target.allowed_hosts, *(ctx.param("allowed_hosts") or [])],
    )
    await ctx.note("target", target.describe())
    async with ctx.step("start_browser") as rec:
        await session.start()
        rec["output"] = {"profile": str(session.profile_dir)}
    try:
        first = await session.goto(target.start_url)
        prompt = (
            f"GOAL: {goal}\nMAX STEPS: {int(ctx.param('max_steps', 25))}\n"
            f"DESTINATION: {target.key or target.start_url} (posture: {target.posture})\n\n"
            f"CURRENT PAGE:\n{format_snapshot(first)}"
        )
        result = await ctx.run_agent(
            prompt, browser_tools(session, ctx, target), system=OPERATOR_SYSTEM,
            max_turns=int(ctx.param("max_steps", 25)) + 4,
        )
    finally:
        async with ctx.step("stop_browser") as rec:
            await session.stop()
            rec["output"] = {"actions": len(session.steps)}
    parsed = result.json_object() or {"status": "partial", "summary": result.text[:800],
                                      "artifacts": []}
    return {
        **parsed, "target": target.describe(), "actions": len(session.steps),
        "steps": [s.describe() for s in session.steps],
    }


register(WorkflowDef(
    "ui_operator",
    "Drive a generation tool's web app (Runway, Kling, Hailuo, Dreamina, LTX, Midjourney, "
    "Krea, Firefly Boards, ComfyUI) toward a stated goal in a persistent logged-in browser "
    "profile, with screenshots per step, a host fence, and approval before any submit.",
    run_ui_operator,
    params={"goal": "str", "destination": "destinations.toml key", "start_url": "https://…",
            "profile": "default", "headless": True, "max_steps": 25,
            "approval_timeout_s": 600, "allowed_hosts": ["extra hosts"]},
))
