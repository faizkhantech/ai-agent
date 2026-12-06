"""HTTP fetch restricted to an allowlist of domains."""

from __future__ import annotations

import html
import re
from collections.abc import Iterable
from urllib.parse import urlparse

import httpx

from ai_agent.tools.base import Tool, ToolError

DEFAULT_ALLOWED_DOMAINS = ("example.com", "en.wikipedia.org", "docs.python.org", "httpbin.org")
MAX_RESPONSE_BYTES = 2_000_000
MAX_TEXT_CHARS = 15_000

_SCRIPT_STYLE = re.compile(r"<(script|style|noscript)\b.*?</\1>", re.IGNORECASE | re.DOTALL)
_TAGS = re.compile(r"<[^>]+>")
_BLANK_LINES = re.compile(r"\n\s*\n+")
_SPACES = re.compile(r"[ \t\r\f\v]+")


def html_to_text(markup: str) -> str:
    text = _SCRIPT_STYLE.sub(" ", markup)
    text = re.sub(r"<(br|/p|/div|/li|/h[1-6]|/tr)\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = html.unescape(_TAGS.sub(" ", text))
    lines = (_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def is_allowed(host: str, allowed: Iterable[str]) -> bool:
    host = host.lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in allowed)


def web_fetch_tool(
    allowed_domains: Iterable[str] = DEFAULT_ALLOWED_DOMAINS,
    *,
    client: httpx.Client | None = None,
    timeout: float = 15.0,
) -> Tool:
    allowed = tuple(d.lower().strip().rstrip(".") for d in allowed_domains if d.strip())
    http = client or httpx.Client(timeout=timeout, follow_redirects=False, headers={"User-Agent": "ai-agent/0.1"})

    def fetch(args: dict) -> str:
        url = args["url"]
        current = url
        # Follow redirects by hand so every hop is checked against the allowlist.
        for _ in range(5):
            parsed = urlparse(current)
            if parsed.scheme not in ("http", "https"):
                raise ToolError(f"only http and https URLs are supported, got {parsed.scheme or 'none'!r}")
            if not parsed.hostname or not is_allowed(parsed.hostname, allowed):
                raise ToolError(f"domain {parsed.hostname!r} is not in the allowlist ({', '.join(allowed) or 'empty'})")
            try:
                response = http.get(current)
            except httpx.HTTPError as exc:
                raise ToolError(f"request failed: {type(exc).__name__}: {exc}") from exc
            if response.is_redirect and "location" in response.headers:
                current = str(response.url.join(response.headers["location"]))
                continue
            break
        else:
            raise ToolError("too many redirects")

        if len(response.content) > MAX_RESPONSE_BYTES:
            raise ToolError(f"response larger than {MAX_RESPONSE_BYTES} bytes")
        if response.status_code >= 400:
            raise ToolError(f"HTTP {response.status_code} for {current}")
        content_type = response.headers.get("content-type", "")
        body = response.text
        if "html" in content_type:
            body = html_to_text(body)
        if len(body) > MAX_TEXT_CHARS:
            body = body[:MAX_TEXT_CHARS] + f"\n...[truncated, {len(body) - MAX_TEXT_CHARS} more characters]"
        return f"URL: {current}\nStatus: {response.status_code}\nContent-Type: {content_type}\n\n{body}"

    return Tool(
        name="web_fetch",
        description=(
            "Fetch a web page over HTTP(S) and return its text content (HTML is converted to plain text). "
            "Only these domains and their subdomains are reachable: " + (", ".join(allowed) or "none") + "."
        ),
        input_schema={
            "type": "object",
            "properties": {"url": {"type": "string", "description": "Absolute http(s) URL to fetch."}},
            "required": ["url"],
            "additionalProperties": False,
        },
        handler=fetch,
    )
