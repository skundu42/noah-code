"""Permission-gated outbound web tools."""

from __future__ import annotations

import asyncio
import http.client
import inspect
import ipaddress
import json
import os
import re
import socket
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Protocol
from urllib.parse import parse_qs, quote_plus, urljoin, urlsplit

from nooa import Skill

from noah_code.approvals import ApprovalBroker
from noah_code.permissions import PermissionCategory, PermissionEngine
from noah_code.tool_output import ToolOutputStore

_DEFAULT_SEARCH = "https://html.duckduckgo.com/html/?q={query}"
_MAX_BYTES = 400_000
_MAX_CHARS = 12_000
_MAX_LINES = 400
_TIMEOUT = 20.0
_USER_AGENT = "noah-code/0.2 (+https://github.com/skundu42/noah-code)"
_MAX_REDIRECTS = 5
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_NAT64_WELL_KNOWN_PREFIX = ipaddress.ip_network("64:ff9b::/96")
_RATE_LIMIT_STATUS = 429
_MAX_RATE_LIMIT_RETRIES = 2
_DEFAULT_BACKOFF_SECONDS = 0.5
_MAX_RETRY_AFTER_SECONDS = 5.0
_DDG_INTERNAL_HOSTS = frozenset(
    {
        "duckduckgo.com",
        "www.duckduckgo.com",
        "html.duckduckgo.com",
        "lite.duckduckgo.com",
        "duck.co",
        "start.duckduckgo.com",
        "spreadprivacy.com",
    }
)

# Module level so tests can stub time without real delays.
_sleep = time.sleep


class WebTransport(Protocol):
    def fetch(self, url: str, *, timeout: float, max_bytes: int) -> tuple[str, str]:
        """Return ``(content_type, body)``."""


@dataclass(frozen=True)
class _HttpTarget:
    scheme: str
    host: str
    port: int
    request_target: str
    addresses: tuple[str, ...]


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str = ""


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """Connect to an already-validated address while preserving the Host header."""

    def __init__(self, target: _HttpTarget, address: str, timeout: float) -> None:
        super().__init__(target.host, target.port, timeout=timeout)
        self._validated_address = address

    def connect(self) -> None:
        self.sock = socket.create_connection(
            (self._validated_address, self.port),
            self.timeout,
        )


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection pinned to validated DNS while retaining TLS SNI checks."""

    def __init__(self, target: _HttpTarget, address: str, timeout: float) -> None:
        self._tls_context = ssl.create_default_context()
        super().__init__(
            target.host,
            target.port,
            timeout=timeout,
            context=self._tls_context,
        )
        self._validated_address = address

    def connect(self) -> None:
        raw_socket = socket.create_connection(
            (self._validated_address, self.port),
            self.timeout,
        )
        try:
            self.sock = self._tls_context.wrap_socket(raw_socket, server_hostname=self.host)
        except BaseException:
            raw_socket.close()
            raise


def _open_pinned_connection(
    target: _HttpTarget, address: str, timeout: float
) -> http.client.HTTPConnection:
    connection_type = _PinnedHTTPSConnection if target.scheme == "https" else _PinnedHTTPConnection
    return connection_type(target, address, timeout)


def _request_pinned(
    target: _HttpTarget,
    address: str,
    *,
    timeout: float,
    max_bytes: int,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, str | None, str | None, str, bytes]:
    connection = _open_pinned_connection(target, address, timeout)
    try:
        req_headers = {
            "Accept": "text/html, text/plain;q=0.9, */*;q=0.1",
            "Connection": "close",
            "User-Agent": _USER_AGENT,
        }
        if headers:
            req_headers.update(headers)
        if body is not None:
            req_headers.setdefault("Content-Length", str(len(body)))
        connection.request(
            method,
            target.request_target,
            body=body,
            headers=req_headers,
        )
        response = connection.getresponse()
        return (
            response.status,
            response.getheader("Location"),
            response.getheader("Retry-After"),
            str(response.getheader("Content-Type") or "text/plain"),
            response.read(max_bytes + 1),
        )
    finally:
        connection.close()


_SENSITIVE_REDIRECT_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-api-key",
        "x-subscription-token",
        "api-key",
    }
)


def _origin_key(url: str) -> tuple[str, str, int]:
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    return (scheme, host, port)


class _PublicWebTransport:
    """Bounded public-web transport with redirect and DNS-rebinding defenses."""

    def fetch(
        self,
        url: str,
        *,
        timeout: float,
        max_bytes: int,
        check_redirect: Callable[[str], None] | None = None,
    ) -> tuple[str, str]:
        return self.request(
            "GET",
            url,
            timeout=timeout,
            max_bytes=max_bytes,
            check_redirect=check_redirect,
        )

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        timeout: float,
        max_bytes: int,
        check_redirect: Callable[[str], None] | None = None,
        follow_redirects: bool = True,
        raise_for_status: bool = False,
    ) -> tuple[str, str]:
        current_url = _require_http_url(url)
        current_method = method.upper()
        current_headers = dict(headers) if headers else None
        current_body = body
        redirects = 0
        rate_limit_retries = 0
        while True:
            target = _validated_public_target(current_url)
            payload: tuple[int, str | None, str | None, str, bytes] | None = None
            connection_error: OSError | None = None
            for address in target.addresses:
                try:
                    payload = _request_pinned(
                        target,
                        address,
                        timeout=timeout,
                        max_bytes=max_bytes,
                        method=current_method,
                        headers=current_headers,
                        body=current_body,
                    )
                except OSError as exc:
                    connection_error = exc
                    continue
                break
            if payload is None:
                if connection_error is not None:
                    raise connection_error
                raise OSError(f"could not connect to public URL: {target.host}")

            status, location, retry_after, content_type, raw_body = payload
            if status == _RATE_LIMIT_STATUS:
                if rate_limit_retries >= _MAX_RATE_LIMIT_RETRIES:
                    raise OSError(f"web rate limited by {target.host}")
                rate_limit_retries += 1
                _sleep(min(_retry_after_seconds(retry_after), _MAX_RETRY_AFTER_SECONDS))
                continue
            if status in _REDIRECT_STATUSES and location:
                if not follow_redirects:
                    raise ValueError(f"unexpected redirect ({status}) from {target.host}")
                if redirects >= _MAX_REDIRECTS:
                    raise ValueError(f"web redirect limit exceeded ({_MAX_REDIRECTS})")
                redirects += 1
                next_url = _require_http_url(urljoin(current_url, location))
                if check_redirect is not None:
                    check_redirect(next_url)
                if current_headers and _origin_key(next_url) != _origin_key(current_url):
                    current_headers = {
                        key: value
                        for key, value in current_headers.items()
                        if key.lower() not in _SENSITIVE_REDIRECT_HEADERS
                    }
                if status in {301, 302, 303} and current_method == "POST":
                    current_method = "GET"
                    current_body = None
                current_url = next_url
                continue

            if raise_for_status and status >= 400:
                raise OSError(f"HTTP {status} from {target.host}")

            if len(raw_body) > max_bytes:
                raw_body = raw_body[:max_bytes]
            charset = "utf-8"
            if "charset=" in content_type:
                charset = content_type.split("charset=", 1)[1].split(";", 1)[0].strip() or "utf-8"
            try:
                decoded = raw_body.decode(charset, errors="replace")
            except LookupError:
                decoded = raw_body.decode("utf-8", errors="replace")
            return content_type, decoded


def _extract_code_lang(attrs_map: dict[str, str | None]) -> str:
    classes = (attrs_map.get("class") or "").split()
    for token in classes:
        for prefix in ("language-", "lang-"):
            if token.startswith(prefix) and len(token) > len(prefix):
                candidate = re.sub(r"[^A-Za-z0-9_+.#-]", "", token[len(prefix) :])
                if candidate:
                    return candidate
    return ""


class _HTMLText(HTMLParser):
    """Convert HTML into clean, readable Markdown preserving structure and code."""

    # Only script/style are CDATA-parsed; noscript/head/svg/template emit real
    # start tags, so skipping must be depth-counted.
    _SKIP_TAGS = frozenset({"script", "style", "noscript", "head", "svg", "template"})
    _HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        # Segments are ("md", text) or ("pre", lang, raw_code).
        self._segments: list[tuple[str, ...]] = []
        self._buf: list[str] = []
        self._skip_depth = 0
        self._in_pre = False
        self._pre_lang = ""
        self._pre_buf: list[str] = []
        self._in_inline_code = False
        self._inline_code_buf: list[str] = []
        self._link_href: str | None = None
        self._link_buf: list[str] = []
        self._heading_level: int | None = None
        self._heading_buf: list[str] = []
        self._list_stack: list[list[Any]] = []
        self._blockquote_depth = 0
        self._in_tr_cell = False

    def _emit_prose(self, text: str) -> None:
        if not text:
            return
        if self._in_inline_code:
            self._inline_code_buf.append(text)
        elif self._link_href is not None:
            self._link_buf.append(text)
        elif self._heading_level is not None:
            self._heading_buf.append(text)
        else:
            self._buf.append(text)

    def _flush_prose_segment(self) -> None:
        if self._buf:
            self._segments.append(("md", "".join(self._buf)))
            self._buf.clear()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        attrs_map = dict(attrs)
        if tag == "pre":
            self._flush_prose_segment()
            self._in_pre = True
            self._pre_lang = _extract_code_lang(attrs_map)
            self._pre_buf = []
            return
        if self._in_pre:
            if tag == "code" and not self._pre_lang:
                self._pre_lang = _extract_code_lang(attrs_map)
            elif tag == "br":
                self._pre_buf.append("\n")
            return
        if tag == "code":
            self._in_inline_code = True
            self._inline_code_buf = []
            return
        if tag in self._HEADING_TAGS:
            self._heading_level = int(tag[1])
            self._heading_buf = []
            return
        if tag == "a":
            raw_href = (attrs_map.get("href") or "").strip()
            if raw_href and not raw_href.startswith(("#", "javascript:", "mailto:")):
                self._link_href = raw_href
                self._link_buf = []
            return
        if tag == "ul":
            self._list_stack.append(["ul", 0])
            self._emit_prose("\n")
            return
        if tag == "ol":
            self._list_stack.append(["ol", 0])
            self._emit_prose("\n")
            return
        if tag == "li":
            indent = "  " * max(len(self._list_stack) - 1, 0)
            if self._list_stack and self._list_stack[-1][0] == "ol":
                self._list_stack[-1][1] += 1
                marker = f"{self._list_stack[-1][1]}. "
            else:
                marker = "- "
            prefix = "> " * self._blockquote_depth
            self._emit_prose(f"\n{prefix}{indent}{marker}")
            return
        if tag == "blockquote":
            self._blockquote_depth += 1
            self._emit_prose("\n\n" + ("> " * self._blockquote_depth))
            return
        if tag in {"strong", "b"}:
            self._emit_prose("**")
            return
        if tag in {"em", "i"}:
            self._emit_prose("*")
            return
        if tag == "hr":
            self._emit_prose("\n\n---\n\n")
            return
        if tag == "br":
            self._emit_prose("\n" + ("> " * self._blockquote_depth))
            return
        if tag == "tr":
            self._in_tr_cell = False
            self._emit_prose("\n")
            return
        if tag in {"td", "th"}:
            if self._in_tr_cell:
                self._emit_prose(" | ")
            self._in_tr_cell = True
            return
        if tag in {"p", "div", "section", "article", "main", "table"}:
            prefix = "> " * self._blockquote_depth
            self._emit_prose(f"\n\n{prefix}" if tag == "p" else f"\n{prefix}")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            if self._skip_depth:
                self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if tag == "pre":
            if self._in_pre:
                raw_code = "".join(self._pre_buf).strip("\r\n")
                self._segments.append(("pre", self._pre_lang, raw_code))
                self._in_pre = False
                self._pre_lang = ""
                self._pre_buf = []
            return
        if self._in_pre:
            return
        if tag == "code" and self._in_inline_code:
            snippet = "".join(self._inline_code_buf).strip()
            self._in_inline_code = False
            self._inline_code_buf = []
            if snippet:
                fence = "``" if "`" in snippet else "`"
                pad = " " if fence == "``" and (snippet.startswith("`") or snippet.endswith("`")) else ""
                self._emit_prose(f"{fence}{pad}{snippet}{pad}{fence}")
            return
        if tag == "a" and self._link_href is not None:
            href = self._link_href
            label = re.sub(r"\s+", " ", "".join(self._link_buf)).strip()
            self._link_href = None
            self._link_buf = []
            if label:
                if label == href:
                    self._emit_prose(href)
                else:
                    self._emit_prose(f"[{label}]({href})")
            return
        if tag in self._HEADING_TAGS and self._heading_level is not None:
            level = self._heading_level
            title = re.sub(r"\s+", " ", "".join(self._heading_buf)).strip()
            self._heading_level = None
            self._heading_buf = []
            if title:
                self._buf.append(f"\n\n{'#' * level} {title}\n\n")
            return
        if tag in {"ul", "ol"}:
            if self._list_stack:
                self._list_stack.pop()
            self._emit_prose("\n")
            return
        if tag == "blockquote":
            if self._blockquote_depth:
                self._blockquote_depth -= 1
            self._emit_prose("\n\n")
            return
        if tag in {"strong", "b"}:
            self._emit_prose("**")
            return
        if tag in {"em", "i"}:
            self._emit_prose("*")
            return
        if tag in {"p", "div", "section", "article", "main", "li", "tr", "table"}:
            self._emit_prose("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_pre:
            self._pre_buf.append(data)
            return
        self._emit_prose(data)

    def text(self) -> str:
        # Close any unclosed pre/inline buffers gracefully.
        if self._in_pre and self._pre_buf:
            self._segments.append(("pre", self._pre_lang, "".join(self._pre_buf).strip("\r\n")))
            self._in_pre = False
            self._pre_buf = []
        self._flush_prose_segment()

        rendered_parts: list[str] = []
        for segment in self._segments:
            if segment[0] == "pre":
                lang, code = segment[1], segment[2]
                fence = "````" if "```" in code else "```"
                rendered_parts.append(f"\n\n{fence}{lang}\n{code}\n{fence}\n\n")
            else:
                raw_md = segment[1]
                # Collapse runs of spaces/tabs per line without harming list indentation.
                lines: list[str] = []
                for line in raw_md.replace("\r\n", "\n").split("\n"):
                    indent_match = re.match(r"^(\s*(?:>\s*)*(?:[-*]|\d+\.)\s+)(.*)$", line)
                    if indent_match is not None:
                        prefix, rest = indent_match.group(1), indent_match.group(2)
                        rest_clean = re.sub(r"[ \t]+", " ", rest).strip()
                        if rest_clean:
                            lines.append(prefix + rest_clean)
                    else:
                        cleaned = re.sub(r"[ \t]+", " ", line).strip()
                        lines.append(cleaned)
                rendered_parts.append("\n".join(lines))

        joined = "".join(rendered_parts)
        # Drop empty emphasis markers produced by empty tags like <b></b>.
        joined = re.sub(r"\*\*\s*\*\*", "", joined)
        joined = re.sub(r"\n{3,}", "\n\n", joined)
        return joined.strip()


def _is_ddg_internal_url(url: str) -> bool:
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if host in _DDG_INTERNAL_HOSTS or host.endswith(".duckduckgo.com"):
        return True
    return parsed.path.startswith("/y.js")


def _normalize_search_href(raw: str) -> str | None:
    href = raw.strip()
    if href.startswith("//"):
        href = f"https:{href}"
    elif href.startswith("/l/"):
        href = f"https://duckduckgo.com{href}"
    if not href.startswith(("http://", "https://")):
        return None
    parsed = urlsplit(href)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path == "/l/":
        target = parse_qs(parsed.query).get("uddg", [None])[0]
        if not target or not target.startswith(("http://", "https://")):
            return None
        if _is_ddg_internal_url(target):
            return None
        return target
    if _is_ddg_internal_url(href):
        return None
    return href


class _SearchLinks(HTMLParser):
    """Extract DuckDuckGo result titles, URLs, and snippets while ignoring chrome/ads."""

    _SKIP_CHROME_TAGS = frozenset({"nav", "header", "footer", "script", "style", "noscript"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.structured_results: list[SearchHit] = []
        self.fallback_results: list[SearchHit] = []
        self._skip_stack: list[str] = []
        self._active_kind: str | None = None  # "result_a" | "snippet" | "fallback_a"
        self._active_tag: str | None = None
        self._active_href: str | None = None
        self._active_buf: list[str] = []

    @property
    def results(self) -> list[tuple[str, str]]:
        """Legacy tuple accessor ``[(title, url), ...]`` for backward compatibility."""
        return [(hit.title, hit.url) for hit in self.hits()]

    def hits(self) -> list[SearchHit]:
        if self.structured_results:
            return list(self.structured_results)
        return list(self.fallback_results)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs_map = dict(attrs)
        classes = set((attrs_map.get("class") or "").split())

        if tag in self._SKIP_CHROME_TAGS or bool(classes & {"result--ad", "badge--ad", "nav-link"}):
            self._skip_stack.append(tag)
            return
        if self._skip_stack:
            return

        if tag == "a" and "result__a" in classes:
            normalized = _normalize_search_href(attrs_map.get("href") or "")
            if normalized is not None:
                self._active_kind = "result_a"
                self._active_tag = tag
                self._active_href = normalized
                self._active_buf = []
            return

        if "result__snippet" in classes and self.structured_results:
            self._active_kind = "snippet"
            self._active_tag = tag
            self._active_href = None
            self._active_buf = []
            return

        if tag == "a" and self._active_kind is None:
            normalized = _normalize_search_href(attrs_map.get("href") or "")
            if normalized is not None:
                self._active_kind = "fallback_a"
                self._active_tag = tag
                self._active_href = normalized
                self._active_buf = []

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        if self._active_kind is not None:
            self._active_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._skip_stack:
            if self._skip_stack[-1] == tag:
                self._skip_stack.pop()
            return
        if self._active_kind is None or tag != self._active_tag:
            return
        text = " ".join(part.strip() for part in self._active_buf if part.strip())
        kind = self._active_kind
        href = self._active_href
        self._active_kind = None
        self._active_tag = None
        self._active_href = None
        self._active_buf = []

        if kind == "result_a" and href and text:
            self.structured_results.append(SearchHit(title=text, url=href))
        elif kind == "snippet" and text and self.structured_results:
            last = self.structured_results[-1]
            if not last.snippet:
                self.structured_results[-1] = SearchHit(
                    title=last.title, url=last.url, snippet=text
                )
        elif kind == "fallback_a" and href and text:
            self.fallback_results.append(SearchHit(title=text, url=href))


class WebTools(Skill):
    """Fetch URLs and search the public web. Both actions are permission-gated."""

    def __init__(
        self,
        engine: PermissionEngine,
        approvals: ApprovalBroker,
        *,
        transport: WebTransport | None = None,
        search_url: str = _DEFAULT_SEARCH,
        timeout: float = _TIMEOUT,
        max_bytes: int = _MAX_BYTES,
        max_chars: int = _MAX_CHARS,
        max_lines: int = _MAX_LINES,
        output_store: ToolOutputStore | None = None,
        search_provider: str | None = None,
    ) -> None:
        super().__init__()
        self._engine = engine
        self._approvals = approvals
        self._transport = transport or _PublicWebTransport()
        self._search_url = search_url
        self._timeout = timeout
        self._max_bytes = max_bytes
        self._max_chars = max_chars
        self._max_lines = max_lines
        self._output_store = output_store
        self._search_provider = search_provider

    def _get_output_store(self) -> ToolOutputStore | None:
        if self._output_store is not None:
            return self._output_store
        try:
            self._output_store = ToolOutputStore()
        except OSError:
            return None
        return self._output_store

    def _bound_fetch_text(self, text: str) -> str:
        lines = text.splitlines(keepends=True)
        if len(text) <= self._max_chars and len(lines) <= self._max_lines:
            return text
        store = self._get_output_store()
        if store is not None:
            try:
                return store.bound(
                    text,
                    max_chars=self._max_chars,
                    max_lines=self._max_lines,
                ).text
            except (OSError, RuntimeError):
                pass
        if len(text) > self._max_chars:
            return text[: self._max_chars] + "\n...(truncated)..."
        return "".join(lines[: self._max_lines]) + "\n...(truncated)..."

    async def fetch(self, url: str) -> str:
        """Read a public HTTP(S) page and return clean Markdown or bounded text."""

        normalized = _require_http_url(url)
        await self._approvals.require(
            self._engine.decide(PermissionCategory.WEBFETCH, normalized, tool="web_fetch")
        )
        loop = asyncio.get_running_loop()

        def _check_redirect(next_url: str) -> None:
            decision = self._engine.decide(
                PermissionCategory.WEBFETCH, next_url, tool="web_fetch"
            )
            asyncio.run_coroutine_threadsafe(
                self._approvals.require(decision), loop
            ).result()

        kwargs: dict[str, object] = {
            "timeout": self._timeout,
            "max_bytes": self._max_bytes,
        }
        if "check_redirect" in inspect.signature(self._transport.fetch).parameters:
            kwargs["check_redirect"] = _check_redirect

        # Blocking network I/O must not freeze the agent event loop.
        content_type, body = await asyncio.to_thread(
            self._transport.fetch,
            normalized,
            **kwargs,  # type: ignore[arg-type]
        )
        text = _to_text(content_type, body)
        return self._bound_fetch_text(text)

    def _resolve_api_search_provider(self) -> tuple[str, str] | None:
        """Return ``(provider_name, api_key)`` if a search API provider is configured."""

        if not hasattr(self._transport, "request"):
            return None
        preferred = (
            self._search_provider or os.environ.get("NOAH_SEARCH_PROVIDER") or ""
        ).strip().lower()
        providers = (
            ("tavily", "TAVILY_API_KEY"),
            ("brave", "BRAVE_API_KEY"),
            ("exa", "EXA_API_KEY"),
        )
        if preferred in {"ddg", "duckduckgo"}:
            return None
        if preferred:
            for name, env_var in providers:
                if name == preferred:
                    key = (os.environ.get(env_var) or "").strip()
                    if not key:
                        raise RuntimeError(f"{name} search requires {env_var}")
                    return name, key
            raise ValueError("Choose ddg, tavily, brave or exa for NOAH_SEARCH_PROVIDER")
        for name, env_var in providers:
            key = (os.environ.get(env_var) or "").strip()
            if key:
                return (name, key)
        return None

    def _search_via_api(self, provider: str, api_key: str, query: str) -> list[SearchHit]:
        req_fn: Any = self._transport.request  # type: ignore[attr-defined]
        if provider == "tavily":
            payload = json.dumps(
                {
                    "api_key": api_key,
                    "query": query,
                    "max_results": 8,
                    "search_depth": "basic",
                }
            ).encode("utf-8")
            _ct, raw = req_fn(
                "POST",
                "https://api.tavily.com/search",
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                body=payload,
                timeout=self._timeout,
                max_bytes=self._max_bytes,
                follow_redirects=False,
                raise_for_status=True,
            )
            data = json.loads(raw)
            return [
                SearchHit(
                    title=str(item.get("title") or item.get("url") or "").strip(),
                    url=str(item.get("url") or "").strip(),
                    snippet=" ".join(str(item.get("content") or "").split())[:280],
                )
                for item in list(data.get("results") or [])
                if isinstance(item, dict) and item.get("url")
            ]

        if provider == "brave":
            url = f"https://api.search.brave.com/res/v1/web/search?q={quote_plus(query)}&count=8"
            _ct, raw = req_fn(
                "GET",
                url,
                headers={
                    "Accept": "application/json",
                    "X-Subscription-Token": api_key,
                },
                timeout=self._timeout,
                max_bytes=self._max_bytes,
                follow_redirects=False,
                raise_for_status=True,
            )
            data = json.loads(raw)
            web_results = (data.get("web") or {}).get("results") or []
            return [
                SearchHit(
                    title=str(item.get("title") or item.get("url") or "").strip(),
                    url=str(item.get("url") or "").strip(),
                    snippet=" ".join(str(item.get("description") or "").split())[:280],
                )
                for item in list(web_results)
                if isinstance(item, dict) and item.get("url")
            ]

        if provider == "exa":
            payload = json.dumps(
                {
                    "query": query,
                    "numResults": 8,
                    "contents": {"text": {"maxCharacters": 280}},
                }
            ).encode("utf-8")
            _ct, raw = req_fn(
                "POST",
                "https://api.exa.ai/search",
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "x-api-key": api_key,
                },
                body=payload,
                timeout=self._timeout,
                max_bytes=self._max_bytes,
                follow_redirects=False,
                raise_for_status=True,
            )
            data = json.loads(raw)
            hits: list[SearchHit] = []
            for item in list(data.get("results") or []):
                if not isinstance(item, dict) or not item.get("url"):
                    continue
                snippet_raw = item.get("text") or ""
                if not snippet_raw and isinstance(item.get("highlights"), list):
                    snippet_raw = " ".join(str(h) for h in item["highlights"])
                hits.append(
                    SearchHit(
                        title=str(item.get("title") or item.get("url") or "").strip(),
                        url=str(item.get("url") or "").strip(),
                        snippet=" ".join(str(snippet_raw).split())[:280],
                    )
                )
            return hits

        raise ValueError(f"unsupported search provider: {provider}")

    def _github_search(self, query: str, source: str, limit: int) -> list[SearchHit]:
        # Explicit source only. Do not forward API keys or follow redirects.
        request = getattr(self._transport, "request", None)
        if request is None:
            raise RuntimeError("Search transport does not support GitHub")
        _, raw = request(
            "GET",
            f"https://api.github.com/search/{source}?q={quote_plus(query)}&per_page={limit}",
            headers={"Accept": "application/vnd.github+json"},
            timeout=self._timeout,
            max_bytes=self._max_bytes,
            follow_redirects=False,
            raise_for_status=True,
        )
        return [
            SearchHit(
                title=str(item.get("title") or item.get("full_name") or ""),
                url=str(item["html_url"]),
                snippet=" ".join(str(item.get("body") or item.get("description") or "").split())[:280],
            )
            for item in json.loads(raw).get("items", [])
            if isinstance(item, dict) and item.get("html_url")
        ]

    async def search(self, query: str, *, limit: int = 8, source: str = "web") -> str:
        """Search the public web or GitHub (source="issues" or "repositories"). Return 1–8 hits."""

        if source not in {"web", "issues", "repositories"}:
            raise ValueError("source must be web, issues or repositories")

        if type(limit) is not int or not 1 <= limit <= 8:
            raise ValueError("search limit must be an integer from 1 to 8")
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("search query is required")
        await self._approvals.require(
            self._engine.decide(
                PermissionCategory.WEBSEARCH, cleaned,
                tool="web_search" if source == "web" else f"github_{source}_search",
            )
        )
        api_cfg = self._resolve_api_search_provider() if source == "web" else None
        if source != "web":
            hits = await asyncio.to_thread(self._github_search, cleaned, source, limit)
        elif api_cfg is not None:
            provider, api_key = api_cfg
            hits = await asyncio.to_thread(self._search_via_api, provider, api_key, cleaned)
        else:
            url = self._search_url.format(query=quote_plus(cleaned))
            _content_type, body = await asyncio.to_thread(
                self._transport.fetch,
                url,
                timeout=self._timeout,
                max_bytes=self._max_bytes,
            )
            if "/anomaly.js" in body or "anomaly-modal" in body:
                raise RuntimeError(
                    "DuckDuckGo requested human verification. Use a known URL with web.fetch, "
                    "select a relevant GitHub source, or configure Tavily, Brave or Exa."
                )
            parser = _SearchLinks()
            parser.feed(body)
            hits = parser.hits()

        unique: list[SearchHit] = []
        seen: set[str] = set()
        for hit in hits:
            try:
                _require_http_url(hit.url)
            except ValueError:
                continue
            if hit.url in seen:
                continue
            seen.add(hit.url)
            unique.append(hit)
            if len(unique) >= limit:
                break
        if not unique:
            return f"No search results for {cleaned!r}."
        label = "Web" if source == "web" else f"GitHub {source}"
        lines = [f"{label} search: {cleaned}", ""]
        for index, hit in enumerate(unique, start=1):
            entry = f"{index}. {hit.title or hit.url}\n   {hit.url}"
            if hit.snippet:
                entry += f"\n   {hit.snippet}"
            lines.append(entry)
        return self._bound_fetch_text("\n".join(lines))


def _retry_after_seconds(header: str | None) -> float:
    """Parse a numeric ``Retry-After`` value; fall back to the default backoff.

    HTTP-date forms are not honored (they would require a clock read); the
    default backoff keeps behavior bounded either way.
    """

    if not header:
        return _DEFAULT_BACKOFF_SECONDS
    try:
        return max(0.0, float(header.strip()))
    except ValueError:
        return _DEFAULT_BACKOFF_SECONDS


def _require_http_url(url: str) -> str:
    cleaned = url.strip()
    if any(ord(character) < 32 or ord(character) == 127 for character in cleaned):
        raise ValueError("url must not contain control characters")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("url must be an http or https URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("url credentials are not allowed")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("url has an invalid port") from exc
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("url has an invalid port")
    if "%" in parsed.hostname:
        raise ValueError("scoped IP addresses are not allowed")
    return parsed.geturl()


def _validated_public_target(url: str) -> _HttpTarget:
    parsed = urlsplit(_require_http_url(url))
    hostname = parsed.hostname or ""
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        try:
            host = hostname.encode("idna").decode("ascii")
        except UnicodeError as exc:
            raise ValueError("url hostname is invalid") from exc
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            records = socket.getaddrinfo(
                host,
                port,
                type=socket.SOCK_STREAM,
                proto=socket.IPPROTO_TCP,
            )
        except socket.gaierror as exc:
            raise ValueError(f"url hostname could not be resolved: {host}") from exc
        addresses = tuple(dict.fromkeys(record[4][0] for record in records))
    else:
        host = address.compressed
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        addresses = (host,)

    if not addresses:
        raise ValueError(f"url hostname could not be resolved: {host}")
    try:
        parsed_addresses = tuple(ipaddress.ip_address(item) for item in addresses)
    except ValueError as exc:
        raise ValueError("url hostname resolved to an invalid address") from exc
    if any(not _is_public_unicast(address) for address in parsed_addresses):
        raise ValueError("url must resolve only to public network addresses")

    request_target = parsed.path or "/"
    if parsed.query:
        request_target = f"{request_target}?{parsed.query}"
    return _HttpTarget(
        scheme=parsed.scheme,
        host=host,
        port=port,
        request_target=request_target,
        addresses=tuple(address.compressed for address in parsed_addresses),
    )


def _is_public_unicast(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return _is_public_unicast(address.ipv4_mapped)
        if address.sixtofour is not None and not _is_public_unicast(address.sixtofour):
            return False
        if address.teredo is not None:
            client_ip, server_ip = address.teredo
            if not (_is_public_unicast(client_ip) and _is_public_unicast(server_ip)):
                return False
        if address in _NAT64_WELL_KNOWN_PREFIX:
            embedded = ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
            return _is_public_unicast(embedded)
        if address.is_site_local:
            return False
    return not (
        not address.is_global
        or address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_unspecified
        or address.is_reserved
    )


def _to_text(content_type: str, body: str) -> str:
    mime = content_type.split(";", 1)[0].strip().lower()
    if mime in {"text/html", "application/xhtml+xml"}:
        parser = _HTMLText()
        parser.feed(body)
        return parser.text()
    return body.strip()
