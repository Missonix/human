"""Bounded RSSHub ingestion for RSS 2.0 and Atom feeds."""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from hashlib import sha256
from html.parser import HTMLParser
from typing import Literal
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

import httpx
from pydantic import BaseModel, ConfigDict

from human.core.clock import Clock
from human.core.environment import ClockMode
from human.world._external_http import MAX_PAYLOAD_BYTES, ExternalHTTP

_ATOM = "{http://www.w3.org/2005/Atom}"
_RSS_CONTENT = "{http://purl.org/rss/1.0/modules/content/}encoded"
_MEDIA_RSS = "{http://search.yahoo.com/mrss/}"
_URL = re.compile(
    r"""(?:(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*://|https?:|mailto:|data:|javascript:|www\.|(?<!/)//)"""
    r"""[^\s<>"'（）()【】\[\]《》，。？！；：、]+""",
    re.IGNORECASE,
)
_HIDDEN_TAGS = {"script", "style"}
_BLOCK_TAGS = {"br", "div", "p", "li"}


class PublicMediaObservation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    content_hash: str
    asset_kind: Literal["image", "photo", "sticker"]
    is_marked_sticker: bool
    public_description: str
    is_public_source: bool


@dataclass(frozen=True, slots=True)
class FeedItem:
    title: str
    summary: str
    item_uid: str = field(default="", compare=False)
    public_media: tuple[PublicMediaObservation, ...] = ()


def rsshub_base_url(value: str) -> httpx.URL:
    """Parse and normalize the absolute HTTP base used to join feed routes."""
    message = "RSSHub 需使用不含参数或片段的 HTTP 基址"
    try:
        parts = urlsplit(value)
        port = parts.port
        base = httpx.URL(value)
        normalized = httpx.URL(str(base).rstrip("/") + "/")
    except (ValueError, httpx.InvalidURL):
        raise ValueError(message) from None
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or port == 0
        or any(
            char in "?#\\" or char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value
        )
    ):
        raise ValueError(message)
    return normalized


def rsshub_route_url(route: str) -> httpx.URL:
    """Parse a route that stays inside the configured RSSHub base."""
    parts = urlsplit(route)
    path = unquote(parts.path)
    if (
        parts.scheme
        or parts.netloc
        or "#" in route
        or not path.strip("/")
        or route.startswith("//")
        or path.startswith("//")
        or "\\" in path
        or any(segment in {".", ".."} for segment in path.split("/"))
        or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in route)
        or any(ord(char) < 32 or ord(char) == 127 for char in path)
    ):
        raise ValueError("RSSHub 路由必须位于配置的基址内")
    try:
        return httpx.URL(route)
    except httpx.InvalidURL as error:
        raise ValueError("RSSHub 路由必须位于配置的基址内") from error


def rsshub_source_key(route: str) -> str:
    """Identify the upstream publication independently of mirrors and query options."""
    path = rsshub_route_url(route).path
    return "rsshub:" + "/".join(part for part in path.split("/") if part)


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


def _read_public_stickers(entry: ET.Element) -> Iterator[PublicMediaObservation]:
    # The publisher must explicitly mark both visibility and sticker status on
    # the Media RSS attachment. MIME family and descriptive text are insufficient.
    media = entry.findall(f"{_MEDIA_RSS}content")
    media.extend(entry.findall(f"{_MEDIA_RSS}group/{_MEDIA_RSS}content"))
    for attachment in media:
        if (
            attachment.get("visibility") != "public"
            or attachment.get("asset_kind") != "sticker"
            or attachment.get("is_marked_sticker") != "true"
        ):
            continue
        fingerprint = attachment.get("content_hash", "").strip()
        description = _read_text(attachment, f"{_MEDIA_RSS}description")[:400]
        if fingerprint and len(fingerprint) <= 128 and description:
            yield PublicMediaObservation(
                content_hash=fingerprint,
                asset_kind="sticker",
                is_marked_sticker=True,
                public_description=description,
                is_public_source=True,
            )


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
        uid_tag = "guid"
    elif root.tag == f"{_ATOM}feed":
        entries = root.findall(f"{_ATOM}entry")
        title = f"{_ATOM}title"
        summaries = (f"{_ATOM}summary", f"{_ATOM}content")
        uid_tag = f"{_ATOM}id"
    else:
        raise ValueError("信息流须为 RSS 2.0 或 Atom")

    result = []
    for entry in entries:
        heading = _read_text(entry, title)
        summary = _read_text(entry, *summaries)
        media = tuple(_read_public_stickers(entry))
        if heading or summary or media:
            raw_uid = (entry.findtext(uid_tag) or "").strip() or "\n".join(
                (heading, summary, *(item.content_hash for item in media))
            )
            result.append(FeedItem(heading, summary, sha256(raw_uid.encode()).hexdigest(), media))
    return tuple(result)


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
        self._base = rsshub_base_url(base_url)
        self._http = ExternalHTTP(
            clock,
            clock_mode=clock_mode,
            allow_network=allow_network,
            timeout_seconds=timeout_seconds,
            transport=transport,
        )

    async def fetch(self, route: str) -> tuple[FeedItem, ...]:
        relative = rsshub_route_url(route)
        try:
            # Keep escaped path segments and query bytes under the existing base authority.
            url = self._base.copy_with(
                raw_path=self._base.raw_path + relative.raw_path.lstrip(b"/")
            )
            return parse_feed(await self._http.read(url))
        except (httpx.HTTPError, httpx.InvalidURL, TimeoutError, ValueError):
            return ()

    async def close(self) -> None:
        await self._http.close()
