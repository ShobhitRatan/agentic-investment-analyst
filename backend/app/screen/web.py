"""Web search and page reading for the screen. No key needed.

Only pages that a search returned can be opened, and only on public addresses: the text of a web page
must not be able to send the model to this computer's own network.
"""

from __future__ import annotations

import html
import ipaddress
import logging
import re
import socket
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx

log = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/140.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}
_PAUSE_SECONDS = 2.0  # between two searches
_MAX_BYTES = 3_000_000
_MAX_REDIRECTS = 4


@dataclass(frozen=True)
class Hit:
    title: str
    url: str
    snippet: str


def plain_text(markup: str) -> str:
    markup = re.sub(r"(?is)<(script|style|noscript|svg|nav|footer|header|ix:header)\b.*?</\1>", " ", markup)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", markup)).split())


def parse_duckduckgo(page: str) -> list[Hit]:
    hits = []
    for block in page.split('class="result__a"')[1:]:
        link = re.search(r'href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if link is None:
            continue
        url = html.unescape(link.group(1))
        target = parse_qs(urlsplit(url).query).get("uddg", [url])[0]
        snippet = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, re.S)
        if target.startswith("http") and "duckduckgo.com/y.js" not in target:  # y.js: an advertisement
            text = plain_text(snippet.group(1)) if snippet else ""
            hits.append(Hit(plain_text(link.group(2)), target, text))
    return hits


def parse_bing(feed: str) -> list[Hit]:
    return [
        Hit(i.findtext("title") or "", i.findtext("link") or "", plain_text(i.findtext("description") or ""))
        for i in ET.fromstring(feed).iter("item")
    ]


def _public(url: str) -> bool:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    try:
        found = socket.getaddrinfo(parts.hostname, None)
    except OSError:
        return False
    return all(ipaddress.ip_address(str(f[4][0]).split("%")[0]).is_global for f in found)


class Web:
    def __init__(self) -> None:
        self._client = httpx.Client(headers=_HEADERS, timeout=20)
        self._last = 0.0
        self.seen: dict[str, Hit] = {}

    def close(self) -> None:
        self._client.close()

    def search(self, query: str, limit: int = 5) -> list[Hit]:
        time.sleep(max(0.0, self._last + _PAUSE_SECONDS - time.monotonic()))
        self._last = time.monotonic()
        hits: list[Hit] = []
        try:
            page = self._client.get("https://html.duckduckgo.com/html/", params={"q": query})
            hits = parse_duckduckgo(page.text) if page.status_code == 200 else []
            if not hits:
                feed = self._client.get("https://www.bing.com/search", params={"q": query, "format": "rss"})
                hits = parse_bing(feed.text)
        except (httpx.HTTPError, ET.ParseError) as exc:
            log.warning("search failed: %s: %s", type(exc).__name__, str(exc)[:120])
        self.seen |= {h.url: h for h in hits[:limit]}
        return hits[:limit]

    def read(self, url: str) -> str:
        """The page as plain text; empty if it cannot be read."""
        if url not in self.seen:
            return ""
        try:
            for _ in range(_MAX_REDIRECTS):
                if not _public(url):
                    return ""
                with self._client.stream("GET", url) as response:
                    if response.is_redirect:
                        url = urljoin(url, response.headers.get("location", ""))
                        continue
                    if response.status_code != 200 or "html" not in response.headers.get("content-type", ""):
                        return ""
                    body = b""
                    for chunk in response.iter_bytes():
                        body += chunk
                        if len(body) > _MAX_BYTES:
                            break
                    return plain_text(body.decode(response.encoding or "utf-8", errors="replace"))
        except (httpx.HTTPError, LookupError) as exc:
            log.info("page not read: %s: %s", type(exc).__name__, str(exc)[:120])
        return ""
