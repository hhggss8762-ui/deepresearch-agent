"""Keep report citations tied to excerpts captured by research tools."""

from __future__ import annotations

import re
from urllib.parse import urlsplit


_MARKER = r"【(?P<source_id>S[1-9]\d*)(?:[｜|](?P<quote>[^】\r\n]*))?】"
_MARKER_RE = re.compile(_MARKER)
_INLINE = re.compile(r"(?P<code>(?P<ticks>`+)(?!`).*?(?<!`)(?P=ticks)(?!`))|" + _MARKER)
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_LINK = re.compile(
    r"!?\[([^\]\r\n]*)\]\(\s*(?:<https?://[^>\r\n]+>|https?://(?:[^()\s]|\([^()\r\n]*\))+)"
    r"(?:[ \t]+\"[^\"\r\n]*\")?[ \t]*\)",
    re.IGNORECASE,
)
_LINK_DEFINITION = re.compile(r"^ {0,3}\[[^\]\r\n]+\]:\s*<?https?://", re.IGNORECASE)
_URL = re.compile(r"<https?://[^>\r\n]+>|https?://[^\s<>\[\]()\"，。；！？]+", re.IGNORECASE)
_PLAIN_MARKER = re.compile(r"\[(?:S[1-9]\d*|\d{1,3})\]|【\d{1,3}】")
_EXCERPT_LIMIT = 600


def _normalize(text: str) -> str:
    return " ".join(text.split())


def source_url(value: object) -> str:
    """Return an HTTP(S) source URL that is safe to render as Markdown."""
    if not isinstance(value, str):
        return ""
    url = value.strip()
    if not url or any(char.isspace() or not char.isprintable() or char in "<>\\\"" for char in url):
        return ""
    try:
        parsed = urlsplit(url)
        if parsed.scheme in {"http", "https"} and parsed.hostname and not parsed.username and not parsed.password:
            return url
    except ValueError:
        pass
    return ""


def add_source(sources: list[dict], url: object, title: object, snippet: object, task_id: str = "") -> str:
    url = source_url(url)
    if not url:
        return ""
    excerpt = _normalize(snippet)[: _EXCERPT_LIMIT // 2] if isinstance(snippet, str) else ""
    for source in sources:
        if source.get("url") == url:
            existing = str(source.get("snippet") or "")
            if excerpt and excerpt not in existing:
                source["snippet"] = f"{existing}\n{excerpt}".strip()[:_EXCERPT_LIMIT]
            return url
    sources.append({"url": url, "title": str(title or url), "snippet": excerpt, "task_id": task_id})
    return url


def add_tool_sources(sources: list[dict], result: object, task_id: str = "") -> set[str]:
    """Register returned search results or papers and return their URLs."""
    if not isinstance(result, dict) or result.get("error"):
        return set()
    found = set()
    for group, url_key, text_key in (("results", "url", "snippet"), ("papers", "pdf_url", "summary")):
        items = result.get(group)
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict):
                url = add_source(sources, item.get(url_key), item.get("title"), item.get(text_key), task_id)
                if url:
                    found.add(url)
    return found


def _evidence_sources(sources: list[dict]) -> dict[str, tuple[str, list[str], dict]]:
    evidence = {}
    for index, source in enumerate(sources, 1):
        url = source_url(source.get("url"))
        snippet = source.get("snippet")
        if url and isinstance(snippet, str) and snippet.strip():
            excerpts = [_normalize(line) for line in snippet[:_EXCERPT_LIMIT].splitlines() if line.strip()]
            evidence[f"S{index}"] = (url, excerpts, source)
    return evidence


def format_evidence(
    sources: list[dict], *, content: str = "", preferred_urls: set[str] | None = None, max_items: int = 15,
) -> str:
    """Show source IDs and verbatim tool excerpts, putting relevant sources first."""
    evidence = _evidence_sources(sources)
    cited = {m["source_id"] for m in _MARKER_RE.finditer(content)}
    preferred = preferred_urls or set()
    ids = sorted(evidence, key=lambda source_id: (source_id not in cited, evidence[source_id][0] not in preferred))
    lines = []
    for source_id in ids[:max_items]:
        url, excerpts, source = evidence[source_id]
        title = _normalize(str(source.get("title") or url))[:160]
        task = source.get("task_id") or "supplementary search"
        lines.append(f"{source_id} | {title} | {url} | Task: {task}")
        lines.extend(f"Excerpt: {excerpt}" for excerpt in excerpts)
    return "\n".join(lines)


def _plain_prose(text: str) -> str:
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("", text)
    return _PLAIN_MARKER.sub("", text)


def filter_body_citations(content: str, sources: list[dict], *, render: bool = False) -> str:
    """Keep only citations carrying a verifiable quote; optionally render their URLs."""
    evidence = _evidence_sources(sources)
    lines = []
    fence = ""
    for line in content.splitlines(keepends=True):
        match = _FENCE.match(line)
        if match:
            delimiters, suffix = match.groups()
            if not fence:
                fence = delimiters
            elif delimiters.startswith(fence) and not suffix.strip():
                fence = ""
            lines.append(line)
            continue
        if fence:
            lines.append(line)
            continue
        if _LINK_DEFINITION.match(line):
            continue
        parts = []
        start = 0
        for match in _INLINE.finditer(line):
            parts.append(_plain_prose(line[start:match.start()]))
            start = match.end()
            if match["code"]:
                parts.append(match[0])
                continue
            source_id = match["source_id"]
            source = evidence.get(source_id)
            quote = _normalize(match["quote"] or "")
            if source and len(quote) >= 8 and any(quote in excerpt for excerpt in source[1]):
                url = source[0]
                destination = f"<{url}>" if "(" in url or ")" in url else url
                parts.append(f"[{source_id}]({destination})" if render else match[0])
        parts.append(_plain_prose(line[start:]))
        lines.append("".join(parts))
    return "".join(lines)


def apply_citation_safe_changes(content: str, replacements: list[tuple[int, int, str]]) -> str:
    """Invalidate old markers on changed lines unless the patch explicitly supplies them."""
    stale = set()
    for start, end, _ in replacements:
        line_start = content.rfind("\n", 0, start) + 1
        line_end = content.find("\n", end - 1)
        for match in _MARKER_RE.finditer(content, line_start, len(content) if line_end < 0 else line_end):
            if not any(a < match.end() and b > match.start() for a, b, _ in replacements):
                stale.add((match.start(), match.end(), ""))
    for start, end, after in sorted([*replacements, *stale], reverse=True):
        content = content[:start] + after + content[end:]
    return content
