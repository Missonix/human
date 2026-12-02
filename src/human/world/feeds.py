"""Bounded RSSHub ingestion for RSS 2.0 and Atom feeds."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from html.parser import HTMLParser
from xml.etree import ElementTree as ET

import httpx

from human.core.clock import Clock
from human.core.environment import ClockMode
from human.world._external_http import MAX_PAYLOAD_BYTES, ExternalHTTP

_ATOM = "{http://www.w3.org/2005/Atom}"
_RSS_CONTENT = "{http://purl.org/rss/1.0/modules/content/}encoded"
_URL = re.compile(
    r"""(?:(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*://|https?:|mailto:|data:|javascript:|www\.|(?<!/)//)"""
    r"""[^\s<>"'（）()【】\[\]《》，。？！；：、]+""",
    re.IGNORECASE,
)
_HIDDEN_TAGS = {"script", "style"}
_BLOCK_TAGS = {"br", "div", "p", "li"}


@dataclass(frozen=True, slots=True)
class FeedItem:
    title: str
    summary: str


class _NoDTD(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise ValueError("信息流 XML 不允许 DTD 或实体声明")


class _PlainText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._hidden: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.rsplit(":", 1)[-1]
        if tag in _HIDDEN_TAGS:
            self._hidden.append(tag)
        elif tag in _BLOCK_TAGS and not self._hidden:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.rsplit(":", 1)[-1]
        if self._hidden and self._hidden[-1] == tag:
            self._hidden.pop()
        elif tag in _BLOCK_TAGS and not self._hidden:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._hidden:
            self.parts.append(data)


def _text_parts(node: ET.Element) -> Iterator[str]:
    yield node.text or ""
    remaining: list[ET.Element | str] = list(reversed(list(node)))
    while remaining:
        child = remaining.pop()
        if isinstance(child, str):
            yield child
            continue
        remaining.append(child.tail or "")
        tag = child.tag.rsplit("}", 1)[-1].lower()
        if tag in _HIDDEN_TAGS:
            continue
        if tag in _BLOCK_TAGS:
            yield " "
            remaining.append(" ")
        yield child.text or ""
        remaining.extend(reversed(list(child)))


def _read_text(entry: ET.Element, *names: str) -> str:
    for name in names:
        node = entry.find(name)
        if node is None:
            continue
        parser = _PlainText()
        parser.feed("".join(_text_parts(node)))
        parser.close()
        clean = " ".join(_URL.sub("", "".join(parser.parts)).split())
        if clean:
            return clean
    return ""


def parse_feed(payload: bytes) -> tuple[FeedItem, ...]:
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError("信息流超过 1 MiB")
    if b"<!ENTITY" in payload:
        raise ValueError("信息流 XML 不允许实体声明")
    try:
        root = ET.fromstring(payload, parser=ET.XMLParser(target=_NoDTD()))
    except (ET.ParseError, LookupError) as exc:
        raise ValueError("信息流 XML 损坏") from exc

    if root.tag == "rss" and root.get("version") == "2.0" and root.find("channel") is not None:
        entries = root.findall("channel/item")
        title = "title"
        summaries = ("description", _RSS_CONTENT)
    elif root.tag == f"{_ATOM}feed":
        entries = root.findall(f"{_ATOM}entry")
        title = f"{_ATOM}title"
        summaries = (f"{_ATOM}summary", f"{_ATOM}content")
    else:
        raise ValueError("信息流须为 RSS 2.0 或 Atom")

    items = (FeedItem(_read_text(entry, title), _read_text(entry, *summaries)) for entry in entries)
    return tuple(item for item in items if item.title or item.summary)


class RSSHubFeedProvider:
    def __init__(
        self,
        base_url: str,
        *,
        clock: Clock,
        clock_mode: ClockMode,
        allow_network: bool = False,
        timeout_seconds: float = 5.0,
        transport: httpx.MockTransport | None = None,
    ) -> None:
        base = httpx.URL(base_url)
        if base.scheme not in {"http", "https"} or not base.host or base.query or base.fragment:
            raise ValueError("RSSHub 需使用不含参数或片段的 HTTP 基址")
        self._base = httpx.URL(str(base).rstrip("/") + "/")
        self._http = ExternalHTTP(
            clock,
            clock_mode=clock_mode,
            allow_network=allow_network,
            timeout_seconds=timeout_seconds,
            transport=transport,
        )

    async def fetch(self, route: str) -> tuple[FeedItem, ...]:
        relative = httpx.URL(route)
        if (
            relative.scheme
            or relative.host
            or relative.fragment
            or "\\" in relative.path
            or ".." in relative.path.split("/")
        ):
            raise ValueError("RSSHub 路由必须位于配置的基址内")
        url = self._base.join(str(relative).lstrip("/"))
        if url.netloc != self._base.netloc or not url.path.startswith(self._base.path):
            raise ValueError("RSSHub 路由必须位于配置的基址内")
        try:
            return parse_feed(await self._http.read(url))
        except (httpx.HTTPError, TimeoutError, ValueError):
            return ()

    async def close(self) -> None:
        await self._http.close()
