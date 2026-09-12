"""The Setwall REST client the ComfyUI nodes use.

Pure Python on purpose: no torch, no PIL, no ComfyUI imports, so the server
repository's own test-suite exercises it against the real REST facade
through an injected transport, and the nodes stay a thin layer over it.

Credentials come from the environment (``SETWALL_URL`` / ``SETWALL_TOKEN``)
or a ``config.ini`` next to this file, never from a node widget, because a
widget's value is serialised into every workflow JSON the user shares.

The valuable part of this module is what it says when something goes wrong:
a ComfyUI user sees a node that turned red, so every error names what
happened and the next move.
"""

from __future__ import annotations

import configparser
import datetime as _dt
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping

DEFAULT_URL = "http://127.0.0.1:8000"
USER_AGENT = "comfyui-setwall/0.1"

# Substrings of the server's own failures. The REST facade answers every tool
# error with HTTP 400, auth included, so the status alone cannot tell an
# unusable token from an unindexed board. The markers come from the server's
# account resolution and from pipeline.select_references; a proxy in front of
# the server may still answer 401/403, which is handled by status.
_AUTH_MARKERS = (
    "requires an api token",
    "unknown api token",
    "authentication required",
    "bearer token supplied",
)
_NOT_INDEXED_MARKERS = ("no embeddings for", "run index_board")

KINDS = ("auth", "not_indexed", "not_setwall", "other")

_FIXES = {
    "auth": (
        "The server rejected the API token. Set SETWALL_TOKEN in ComfyUI's environment "
        "or the token in config.ini next to the node pack (from POST /api/v1/accounts, shown once)."
    ),
    "not_indexed": (
        "That board is not indexed on this server. Run Setwall: Index Board on it first, "
        "then queue again."
    ),
    "not_setwall": (
        "That address is probably not a Setwall server. Check SETWALL_URL (or url in "
        "config.ini) points at the server root, not at a page."
    ),
}


def classify(message: str, status: int = 0, *, json_body: bool = True) -> str:
    """Which of ``KINDS`` a server answer is, from its status and message."""
    if not json_body:
        return "not_setwall"
    lowered = message.lower()
    if status in (401, 403) or any(m in lowered for m in _AUTH_MARKERS):
        return "auth"
    if any(m in lowered for m in _NOT_INDEXED_MARKERS):
        return "not_indexed"
    return "other"


class SetwallConfigError(RuntimeError):
    """No token, or a bad config file."""


class SetwallAPIError(RuntimeError):
    """The server answered with an error; ``remediation`` is its advice.

    ``kind`` is one of ``KINDS``; ``str()`` leads with the fix for that kind
    so the sentence on the red node says what to do before what went wrong.
    """

    def __init__(self, message: str, *, remediation: str = "", status: int = 0,
                 kind: str = "other") -> None:
        super().__init__(message)
        self.message = message
        self.remediation = remediation
        self.status = status
        self.kind = kind if kind in KINDS else "other"

    def __str__(self) -> str:
        fix = _FIXES.get(self.kind, "")
        head = f"{fix} Server said: " if fix else ""
        tail = f" ({self.remediation})" if self.remediation else ""
        return f"Setwall: {head}{self.message}{tail}"


class Transport(Protocol):
    """One HTTP call → ``(status, headers, body)``."""

    def request(
        self, method: str, url: str, *, headers: Mapping[str, str],
        json_body: Any | None = None, data: bytes | None = None, timeout: float = 120.0,
    ) -> tuple[int, dict[str, str], bytes]: ...


class RequestsTransport:
    """Default transport (``requests`` is the node pack's one dependency)."""

    def request(
        self, method: str, url: str, *, headers: Mapping[str, str],
        json_body: Any | None = None, data: bytes | None = None, timeout: float = 120.0,
    ) -> tuple[int, dict[str, str], bytes]:
        import requests

        r = requests.request(method, url, headers=dict(headers), json=json_body, data=data,
                             timeout=timeout)
        return r.status_code, {k.lower(): v for k, v in r.headers.items()}, r.content


class UrllibTransport:
    """Stdlib fallback when ``requests`` is absent."""

    def request(
        self, method: str, url: str, *, headers: Mapping[str, str],
        json_body: Any | None = None, data: bytes | None = None, timeout: float = 120.0,
    ) -> tuple[int, dict[str, str], bytes]:
        import urllib.error
        import urllib.request

        body = data
        hdrs = dict(headers)
        if json_body is not None:
            body = json.dumps(json_body).encode()
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=body, method=method, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def default_transport() -> Transport:
    try:
        import requests  # noqa: F401
    except ImportError:
        return UrllibTransport()
    return RequestsTransport()


@dataclass(frozen=True)
class SetwallConfig:
    url: str = DEFAULT_URL
    token: str = ""

    @classmethod
    def load(cls, env: Mapping[str, str] | None = None,
             ini_path: str | Path | None = None) -> SetwallConfig:
        """Environment first, then ``[setwall] url / token`` in the ini."""
        env = os.environ if env is None else env
        url = env.get("SETWALL_URL", "").strip()
        token = env.get("SETWALL_TOKEN", "").strip()
        if ini_path and Path(ini_path).is_file() and not (url and token):
            cp = configparser.ConfigParser()
            try:
                cp.read(ini_path)
            except configparser.Error as exc:
                raise SetwallConfigError(f"Could not read {ini_path}: {exc}") from exc
            if cp.has_section("setwall"):
                url = url or cp.get("setwall", "url", fallback="").strip()
                token = token or cp.get("setwall", "token", fallback="").strip()
        if not token:
            raise SetwallConfigError(
                "No Setwall token. Set SETWALL_TOKEN (and SETWALL_URL) in ComfyUI's "
                "environment, or copy config.example.ini to config.ini next to the node "
                "pack and fill in the token your Setwall server issued."
            )
        return cls(url=(url or DEFAULT_URL).rstrip("/"), token=token)


class SetwallClient:
    def __init__(self, config: SetwallConfig, transport: Transport | None = None,
                 timeout: float = 120.0) -> None:
        self.config = config
        self.transport = transport or default_transport()
        self.timeout = timeout

    # -- plumbing ----------------------------------------------------------

    def url(self, path: str) -> str:
        return f"{self.config.url}{path if path.startswith('/') else '/' + path}"

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        h = {"Authorization": f"Bearer {self.config.token}", "User-Agent": USER_AGENT,
             "Accept": "application/json"}
        if extra:
            h.update(extra)
        return h

    def _call(self, method: str, path: str, *, json_body: Any | None = None,
              data: bytes | None = None, headers: Mapping[str, str] | None = None,
              timeout: float | None = None) -> dict[str, Any]:
        status, _hdrs, body = self.transport.request(
            method, self.url(path), headers=self._headers(headers), json_body=json_body,
            data=data, timeout=timeout or self.timeout,
        )
        try:
            parsed = json.loads(body.decode() or "{}")
        except (ValueError, UnicodeDecodeError):
            snippet = body[:200].decode(errors="replace").strip()
            if status in (401, 403):  # a proxy in front of the server
                raise SetwallAPIError(f"HTTP {status}: {snippet}", status=status,
                                      kind="auth") from None
            raise SetwallAPIError(
                f"{self.url(path)} answered HTTP {status} with something that is not JSON: "
                f"{snippet!r}", status=status, kind="not_setwall",
            ) from None
        if status >= 400 or (isinstance(parsed, dict) and parsed.get("error")):
            msg = parsed.get("message") if isinstance(parsed, dict) else str(parsed)
            rem = parsed.get("remediation", "") if isinstance(parsed, dict) else ""
            message = str(msg or f"HTTP {status}")
            raise SetwallAPIError(message, remediation=str(rem or ""), status=status,
                                  kind=classify(f"{message} {rem or ''}", status))
        return parsed if isinstance(parsed, dict) else {"result": parsed}

    # -- the API -----------------------------------------------------------

    def account(self) -> dict[str, Any]:
        return self._call("GET", "/api/v1/account")

    def index(self, board_url: str, *, max_pins: int = 50) -> dict[str, Any]:
        return self._call("POST", "/api/v1/index",
                          json_body={"board_url": board_url, "max_pins": int(max_pins)},
                          timeout=600.0)

    def select(self, board_url: str, scene: str, *, k: int | None = None,
               target_model: str = "fal/seedance_2_5_ref2v", order: str = "relevance",
               diversity: float = 0.7, curate: bool = False) -> dict[str, Any]:
        return self._call("POST", "/api/v1/select", json_body={
            "board_url": board_url, "scene": scene, "k": k, "target_model": target_model,
            "order": order, "diversity": float(diversity), "curate": bool(curate),
        })

    def export_selection(self, board_url: str, scene: str, **kw: Any) -> dict[str, Any]:
        return self._call("POST", "/api/v1/export",
                          json_body={"board_url": board_url, "scene": scene, **kw})

    def generate(self, board_url: str, scene: str, *, model: str = "fal/seedance_2_5_ref2v",
                 source_video: str | None = None, duration_s: float | None = None,
                 aspect: str | None = None, seed: int | None = None, diversity: float = 0.7,
                 order: str = "relevance", dry_run: bool = False) -> dict[str, Any]:
        return self._call("POST", "/api/v1/generate", json_body={
            "board_url": board_url, "scene": scene, "model": model,
            "source_video": source_video, "duration_s": duration_s, "aspect": aspect,
            "seed": seed, "diversity": float(diversity), "order": order, "dry_run": bool(dry_run),
        }, timeout=1800.0)

    def keep(self, video: str, board_url: str, *, title: str | None = None,
             max_frames: int = 8, keep_video: bool = True) -> dict[str, Any]:
        return self._call("POST", "/api/v1/keep", json_body={
            "video": video, "board_url": board_url, "title": title,
            "max_frames": int(max_frames), "keep_video": bool(keep_video),
        }, timeout=600.0)

    def store_provider_key(
        self, provider: str, api_key: str, *, model: str | None = None,
        base_url: str | None = None, make_default: bool = True,
    ) -> dict[str, Any]:
        return self._call("POST", "/api/v1/provider_keys", json_body={
            "provider": provider, "api_key": api_key, "model": model, "base_url": base_url,
            "make_default": bool(make_default),
        })

    def upload(self, data: bytes, filename: str, content_type: str | None = None) -> dict[str, Any]:
        return self._call("POST", "/api/v1/upload", data=data, headers={
            "X-Filename": filename,
            "Content-Type": content_type or "application/octet-stream",
        }, timeout=600.0)

    def list_edits(self) -> dict[str, Any]:
        return self._call("GET", "/api/v1/edits")

    def create_edit(self, source: str, *, name: str | None = None,
                    board_url: str | None = None) -> dict[str, Any]:
        return self._call("POST", "/api/v1/edits",
                          json_body={"source": source, "name": name, "board_url": board_url},
                          timeout=600.0)

    def edit(self, edit_id: int) -> dict[str, Any]:
        return self._call("GET", f"/api/v1/edits/{int(edit_id)}")

    def export_edit(self, edit_id: int, *, timeline: bool = True,
                    include_cuts: bool = False) -> dict[str, Any]:
        return self._call("POST", f"/api/v1/edits/{int(edit_id)}/export",
                          json_body={"timeline": timeline, "include_cuts": include_cuts},
                          timeout=1800.0)

    # -- bytes -------------------------------------------------------------

    def image_url(self, content_hash: str) -> str:
        return self.url(f"/api/v1/images/{content_hash}")

    def download(self, url: str, *, timeout: float | None = None, label: str = "") -> bytes:
        """GET bytes; the Bearer rides ONLY to our own origin (never to a CDN
        or a provider's signed URL). A User-Agent always goes: at least one
        image CDN answers a UA-less request with HTTP 202 and zero bytes, an
        empty file rather than an error, so an empty 2xx body is refused here
        and ``label`` (the slot) names it."""
        own = url.startswith(self.config.url + "/")
        headers = self._headers({"Accept": "*/*"}) if own else {"User-Agent": USER_AGENT}
        status, _hdrs, body = self.transport.request(
            "GET", url, headers=headers, timeout=timeout or self.timeout,
        )
        who = f"{label}: " if label else ""
        if status >= 400:
            raise SetwallAPIError(f"{who}download failed: HTTP {status} for {url}",
                                  status=status)
        if not body:
            raise SetwallAPIError(
                f"{who}{url} answered HTTP {status} with zero bytes. Some image hosts "
                f"answer an empty body instead of an error. Re-index the board and queue "
                f"again.", status=status,
            )
        return body

    def fetch_reference(self, image: Mapping[str, Any],
                        content_hash: str | None = None) -> bytes:
        """The bytes of one selected reference: our own copy by content hash
        (the pixels that were embedded), else the public URL, else the
        server's file when ComfyUI runs beside Setwall on one disk."""
        position = image.get("position")
        label = f"Slot {int(position) + 1}" if position is not None else "A reference"
        errors: list[str] = []
        if content_hash:
            try:
                return self.download(self.image_url(content_hash), label=label)
            except SetwallAPIError as exc:
                errors.append(exc.message)
        url = str(image.get("url") or "")
        if url:
            try:
                return self.download(url, label=label)
            except SetwallAPIError as exc:
                errors.append(exc.message)
        else:
            errors.append("the server published no URL for it")
        local = str(image.get("local_path") or "").strip()
        if local and os.path.isfile(local):
            try:
                return Path(local).read_bytes()
            except OSError as exc:
                errors.append(f"could not read its file {local} ({exc})")
        else:
            errors.append(f"its file ({local or 'unknown'}) is not on this machine")
        raise SetwallAPIError(
            f"{label} has no readable image: " + "; ".join(errors) + ". Re-index the board, "
            "or run ComfyUI on the same host as Setwall so its files can be read."
        )


def reference_hashes(result: Mapping[str, Any]) -> dict[int, str]:
    """position → content_hash from a select answer."""
    out: dict[int, str] = {}
    for row in (result.get("selection") or {}).get("images", []):
        if row.get("content_hash") is not None:
            out[int(row.get("position", -1))] = str(row["content_hash"])
    return out


def slate_line(count: int, model: str, date: str) -> str:
    """The slate that rides on every Setwall surface.

    The model key is uppercased verbatim rather than prettified: this line is
    provenance, and provenance that can be pasted back into the registry is
    worth more than provenance that has been reworded.
    """
    unit = "REF" if count == 1 else "REFS"
    return f"{count} {unit} · {model.upper()} · {date} · MADE WITH SETWALL"


def cheatsheet(result: Mapping[str, Any], date: str | None = None) -> str:
    """The slate line, then ``@ImageN: why (rel · nov)`` in selection order,
    then the ranker's notes and the curation verdict, for a prompt node.

    The board's name and URL are deliberately absent: this string is meant
    to be wired into a text node and burned into an export, and board names
    do not appear on surfaces that leave the building.
    """
    images = sorted(result.get("images", []), key=lambda i: int(i.get("position", 0)))
    selection = result.get("selection") or {}
    scored = {int(r["position"]): r for r in selection.get("images") or []
              if isinstance(r.get("position"), int)}
    when = date or _dt.date.today().isoformat()
    lines = [slate_line(len(images), str(result.get("model") or "unknown"), when)]
    for img in images:
        pos = int(img.get("position", 0))
        line = f"@Image{pos + 1}: {img.get('why') or ''}".rstrip()
        scores = scored.get(pos, {})
        if "relevance" in scores:
            detail = f"rel {scores['relevance']}"
            if "novelty" in scores:
                detail += f" · nov {scores['novelty']}"
            line += f" ({detail})"
        lines.append(line)
    notes = selection.get("notes") or []
    if notes:
        lines.append("")
        lines.extend(f"NOTE: {note}" for note in notes)
    curation = result.get("curation")
    if curation:
        lines.append("")
        if isinstance(curation, dict):
            by_hash = {r.get("content_hash"): pos for pos, r in scored.items()}
            drops = [f"@Image{by_hash[h] + 1}" if h in by_hash else str(h)[:12]
                     for h in curation.get("drops") or []]
            keeps = curation.get("keeps") or []
            summary = f"CURATION: {len(keeps)} keep · {len(drops)} drop"
            if drops:
                summary += f" ({', '.join(drops)})"
            judges = curation.get("judges_counted")
            if judges:
                summary += f" · {judges} judges"
            lines.append(summary)
        else:
            lines.append(f"CURATION: {curation}")
    return "\n".join(lines)
