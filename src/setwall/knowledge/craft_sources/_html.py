"""A small, dependency-free page reader (``bs4`` is not a dependency).

Collects what the craft adapters need from a page: title, meta tags, visible
text, links, iframes, ``<dt>/<dd>`` pairs, ld+json blocks, images. Nothing
here fetches.
"""

from __future__ import annotations

import contextlib
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

_SKIP = {"script", "style", "noscript", "template", "svg"}
_BLOCK = {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd", "tr",
          "section", "article", "header", "footer", "figcaption", "blockquote"}


@dataclass
class Page:
    title: str | None = None
    h1: str | None = None
    meta: dict[str, str] = field(default_factory=dict)
    text: str = ""
    lines: list[str] = field(default_factory=list)
    links: list[tuple[str, str]] = field(default_factory=list)
    iframes: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    dt_dd: dict[str, str] = field(default_factory=dict)
    ld_json: list[Any] = field(default_factory=list)

    def og(self, key: str) -> str | None:
        return self.meta.get(f"og:{key}") or self.meta.get(key)


class _Parser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.page = Page()
        self._skip_depth = 0
        self._chunks: list[str] = []
        self._current_tag: list[str] = []
        self._in_title = False
        self._in_h1 = False
        self._h1_parts: list[str] = []
        self._title_parts: list[str] = []
        self._dt: str | None = None
        self._dd_parts: list[str] | None = None
        self._ld: list[str] | None = None
        self._link: tuple[str, list[str]] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        if tag == "script" and a.get("type", "").lower() == "application/ld+json":
            self._ld = []
            return
        if tag in _SKIP:
            self._skip_depth += 1
            return
        if tag == "meta":
            key = a.get("property") or a.get("name") or a.get("itemprop")
            if key and a.get("content") is not None and key not in self.page.meta:
                self.page.meta[key] = a["content"].strip()
        elif tag == "title":
            self._in_title = True
        elif tag == "h1" and self.page.h1 is None:
            self._in_h1 = True
        elif tag == "a" and a.get("href"):
            self._link = (a["href"], [])
        elif tag == "iframe" and a.get("src"):
            self.page.iframes.append(a["src"])
        elif tag in ("img", "source", "video") and (a.get("src") or a.get("data-src")
                                                    or a.get("poster")):
            for key in ("src", "data-src", "poster"):
                if a.get(key):
                    self.page.images.append(a[key])
        elif tag == "dt":
            self._flush_dd()
            self._dt = ""
        elif tag == "dd" and self._dt is not None:
            self._dd_parts = []
        if tag in _BLOCK:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._ld is not None:
            raw = "".join(self._ld).strip()
            self._ld = None
            with contextlib.suppress(ValueError):
                self.page.ld_json.append(json.loads(raw))
            return
        if tag in _SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag == "title":
            self._in_title = False
            self.page.title = " ".join("".join(self._title_parts).split()) or None
        elif tag == "h1" and self._in_h1:
            self._in_h1 = False
            self.page.h1 = " ".join("".join(self._h1_parts).split()) or None
        elif tag == "a" and self._link is not None:
            href, parts = self._link
            self.page.links.append((href, " ".join("".join(parts).split())))
            self._link = None
        elif tag == "dd":
            self._flush_dd()
        elif tag == "dl":
            self._flush_dd()
            self._dt = None
        if tag in _BLOCK:
            self._chunks.append("\n")

    def _flush_dd(self) -> None:
        if self._dt is not None and self._dd_parts is not None:
            key = " ".join(self._dt.split()).rstrip(":")
            value = " ".join("".join(self._dd_parts).split())
            if key and value:
                self.page.dt_dd[key] = (
                    f"{self.page.dt_dd[key]}, {value}" if key in self.page.dt_dd else value
                )
        self._dd_parts = None

    def handle_data(self, data: str) -> None:
        if self._ld is not None:
            self._ld.append(data)
            return
        if self._skip_depth:
            return
        if self._in_title:
            self._title_parts.append(data)
        if self._in_h1:
            self._h1_parts.append(data)
        if self._link is not None:
            self._link[1].append(data)
        if self._dt is not None and self._dd_parts is None and not self._in_h1:
            self._dt += data  # inside a <dt> (dd not yet opened)
        if self._dd_parts is not None:
            self._dd_parts.append(data)
        self._chunks.append(data)

    def finish(self) -> Page:
        self._flush_dd()
        text = "".join(self._chunks)
        lines = [" ".join(line.split()) for line in text.splitlines()]
        self.page.lines = [line for line in lines if line]
        self.page.text = "\n".join(self.page.lines)
        return self.page


def parse_html(html: str) -> Page:
    parser = _Parser()
    parser.feed(html or "")
    parser.close()
    return parser.finish()


def strip_tags(html: str) -> str:
    return parse_html(html).text


_LABEL_SEP = r"\s*[:\-–—]?\s*"  # noqa: RUF001 - the dashes people type


def label_values(lines: list[str], labels: list[str]) -> dict[str, str]:
    """``{"Director": "Name"}`` from lines like ``Director: Name`` or
    ``Director Name`` (label at the start, value after). The first hit per
    label wins; labels are matched case-insensitively and by their first
    word so ``DoP`` and ``DOP`` agree."""
    out: dict[str, str] = {}
    for label in labels:
        pattern = re.compile(rf"^{re.escape(label)}{_LABEL_SEP}(?P<value>.+)$", re.IGNORECASE)
        for i, line in enumerate(lines):
            m = pattern.match(line)
            value = None
            if m and m.group("value").strip():
                value = m.group("value").strip()
            elif line.strip().lower() == label.lower() and i + 1 < len(lines):
                value = lines[i + 1].strip()
            if value and not any(value.lower() == other.lower() for other in labels):
                out[label] = value[:200]
                break
    return out


def first_embed(iframes: list[str]) -> str | None:
    for src in iframes:
        if re.search(r"(vimeo\.com|youtube(-nocookie)?\.com|youtu\.be)", src):
            return src
    return iframes[0] if iframes else None


def year_of(text: str | None) -> int | None:
    if not text:
        return None
    m = re.search(r"\b(19[2-9]\d|20[0-4]\d)\b", str(text))
    return int(m.group(1)) if m else None


def duration_seconds(text: str | None) -> int | None:
    """``12 min``, ``12:34``, ``1h 02m``, ``PT12M34S`` → seconds."""
    if not text:
        return None
    t = str(text).strip().lower()
    m = re.match(r"^pt(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?$", t)
    if m and any(m.groups()):
        h, mi, s = (int(x or 0) for x in m.groups())
        return h * 3600 + mi * 60 + s
    m = re.match(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$", t)
    if m:
        parts = [int(x) for x in m.groups() if x is not None]
        return (parts[0] * 3600 + parts[1] * 60 + parts[2]) if len(parts) == 3 \
            else parts[0] * 60 + parts[1]
    total = 0
    found = False
    for num, unit in re.findall(r"(\d+)\s*(h|hr|hour|m|min|minute|s|sec|second)s?\b", t):
        found = True
        n = int(num)
        total += n * 3600 if unit.startswith("h") else n * 60 if unit.startswith("m") else n
    return total if found else None
