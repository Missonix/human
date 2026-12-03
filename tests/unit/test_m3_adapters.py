from collections.abc import AsyncIterator
from datetime import date, datetime, timedelta
from pathlib import Path
from shutil import copyfile

import httpx
import pytest

from human.config import load_config
from human.core.clock import TZ, RealClock, SimClock
from human.core.environment import ClockMode
from human.persona import LocationSpec, load_character
from human.world._external_http import MAX_PAYLOAD_BYTES, ExternalNetworkDisabled
from human.world.feeds import FeedItem, PublicMediaObservation, RSSHubFeedProvider, parse_feed
from human.world.weather import OpenMeteoWeatherProvider, Weather, fallback_weather

DAY = date(2026, 12, 12)
START = datetime(2026, 12, 12, 8, tzinfo=TZ)
CHARACTER_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/characters"
RSSHUB_URL = "https://feeds.invalid/rsshub"
RSS = """
<rss version="2.0"><channel><item>
  <title>南京书展 http://news.invalid/link</title>
  <link>https://news.invalid/another</link>
  <description><![CDATA[<p>周六开展。<a href="https://news.invalid/href">免票入场</a></p>
  <p>海报 //images.invalid/poster.png</p><script>hidden</script>]]></description>
</item></channel></rss>
""".encode()
ATOM = """
<feed xmlns="http://www.w3.org/2005/Atom"><entry>
  <id>https://news.invalid/id</id>
  <title type="html">南京书展 &lt;a href="https://news.invalid/title"&gt;预告&lt;/a&gt;</title>
  <link href="https://news.invalid/entry"/>
  <content type="xhtml"><div xmlns="http://www.w3.org/1999/xhtml">
  <p>周六开展。<a href="https://news.invalid/href">免票入场</a></p>
  <p>海报 www.images.invalid/poster.png</p><style>hidden</style></div></content>
</entry></feed>
""".encode()


@pytest.fixture
def location() -> LocationSpec:
    return load_character("lin-su", character_root=CHARACTER_FIXTURES).location


class TrackingTransport(httpx.MockTransport):
    closed = False

    async def aclose(self) -> None:
        self.closed = True
        await super().aclose()


@pytest.mark.asyncio
async def test_open_meteo_uses_current_role_coordinates_and_requested_day(
    location: LocationSpec,
) -> None:
    def forecast(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.open-meteo.com"
        assert request.url.path == "/v1/forecast"
        assert dict(request.url.params) == {
            "latitude": str(location.latitude),
            "longitude": str(location.longitude),
            "daily": "temperature_2m_mean,precipitation_sum",
            "timezone": "Asia/Shanghai",
            "start_date": "2026-12-12",
            "end_date": "2026-12-12",
        }
        return httpx.Response(
            200,
            json={
                "daily": {
                    "time": ["2026-12-11", "2026-12-12"],
                    "temperature_2m_mean": [4, 8.5],
                    "precipitation_sum": [0, 2.1],
                }
            },
        )

    transport = TrackingTransport(forecast)
    clock = RealClock()
    provider = OpenMeteoWeatherProvider(
        location, clock=clock, clock_mode=ClockMode.REAL, transport=transport
    )
    try:
        assert location.city == "南京"
        assert await provider.weather_for_day(DAY) == Weather(
            day=DAY, temperature_c=8.5, precipitation_mm=2.1, source="open_meteo"
        )
        await provider.close()
        assert transport.closed
        with pytest.raises(RuntimeError, match="client has been closed"):
            await provider.weather_for_day(DAY)
    finally:
        await provider.close()
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "daily",
    [
        b"broken JSON",
        b'{"daily":{"time":["2026-12-11"],"temperature_2m_mean":[8],"precipitation_sum":[2]}}',
        b'{"daily":{"time":["2026-12-12"],"temperature_2m_mean":[],"precipitation_sum":[2]}}',
        b'{"daily":{"time":["2026-12-12"],"temperature_2m_mean":[8],"precipitation_sum":[-1]}}',
        b'{"daily":{"time":["2026-12-12"],"temperature_2m_mean":[true],"precipitation_sum":[2]}}',
        b'{"daily":{"time":["2026-12-12"],"temperature_2m_mean":[-1e308],"precipitation_sum":[2]}}',
        b'{"daily":{"time":["2026-12-12"],"temperature_2m_mean":[8],"precipitation_sum":[1e308]}}',
    ],
)
async def test_open_meteo_broken_responses_use_role_monthly_weather(
    location: LocationSpec, daily: bytes
) -> None:
    clock = RealClock()
    provider = OpenMeteoWeatherProvider(
        location,
        clock=clock,
        clock_mode=ClockMode.REAL,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=daily)),
    )
    try:
        value = await provider.weather_for_day(DAY)
        monthly = location.monthly_fallback_weather[DAY.month]
        assert value == Weather(
            day=DAY, temperature_c=monthly.temperature_c, precipitation_mm=monthly.precipitation_mm
        )
        assert value != fallback_weather(load_character("jiang-haiyi").location, DAY)
    finally:
        await provider.close()
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("xml", "title"), [(RSS, "南京书展"), (ATOM, "南京书展 预告")])
async def test_rsshub_reads_both_formats_and_only_returns_text(xml: bytes, title: str) -> None:
    def feed(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"{RSSHUB_URL}/events/reading?limit=2"
        assert request.headers["Accept-Encoding"] == "identity"
        return httpx.Response(200, content=xml)

    transport = TrackingTransport(feed)
    clock = RealClock()
    provider = RSSHubFeedProvider(
        RSSHUB_URL, clock=clock, clock_mode=ClockMode.REAL, transport=transport
    )
    try:
        assert await provider.fetch("/events/reading?limit=2") == (
            FeedItem(title, "周六开展。免票入场 海报"),
        )
        for route in ("https://other.invalid/feed", "//other.invalid/feed", "../feed"):
            with pytest.raises(ValueError, match="配置的基址"):
                await provider.fetch(route)
        await provider.close()
        assert transport.closed
        with pytest.raises(RuntimeError, match="client has been closed"):
            await provider.fetch("events/reading")
    finally:
        await provider.close()
        await clock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route",
    [
        "/topic:news/items",
        "/topic:news/%E5%B1%95%2F%E4%BC%9A?limit=2&filter=x%2Fy",
    ],
)
async def test_rsshub_fetches_configured_colon_route(tmp_path: Path, route: str) -> None:
    config_path = tmp_path / "rehearsal.toml"
    copyfile("config/rehearsal.toml", config_path)
    copyfile("config/llm.toml", tmp_path / "llm.toml")
    (tmp_path / "runtime.toml").write_text(
        f'rsshub_base_url = "{RSSHUB_URL}"\nrsshub_route = "{route}"\n'
    )
    config = load_config(config_path, read_dotenv=False)

    def feed(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"{RSSHUB_URL}{route}"
        return httpx.Response(200, content=RSS)

    clock = RealClock()
    provider = RSSHubFeedProvider(
        config.runtime.rsshub_base_url,
        clock=clock,
        clock_mode=config.clock.mode,
        transport=httpx.MockTransport(feed),
    )
    try:
        assert await provider.fetch(config.runtime.rsshub_route) == (
            FeedItem("南京书展", "周六开展。免票入场 海报"),
        )
    finally:
        await provider.close()
        await clock.close()


def test_atom_ingests_only_explicit_public_sticker_metadata() -> None:
    [item] = parse_feed(
        """
        <feed xmlns="http://www.w3.org/2005/Atom" xmlns:media="http://search.yahoo.com/mrss/">
          <entry>
            <media:content visibility="public" asset_kind="photo"
                           is_marked_sticker="true" content_hash="x">
              <media:description>照片</media:description>
            </media:content>
            <media:content visibility="public" asset_kind="sticker" content_hash="x">
              <media:description>未标记贴图</media:description>
            </media:content>
            <media:group>
              <media:content visibility="public" asset_kind="sticker"
                             is_marked_sticker="true" content_hash="x">
                <media:description>猫咪 &lt;b&gt;贴图&lt;/b&gt; https://example.invalid/x</media:description>
              </media:content>
            </media:group>
          </entry>
        </feed>
        """.encode()
    )
    assert item.public_media == (
        PublicMediaObservation(
            content_hash="x",
            asset_kind="sticker",
            is_marked_sticker=True,
            public_description="猫咪 贴图",
            is_public_source=True,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "xml",
    [
        b"<rss version='2.0'><channel>",
        b"<html/>",
        b"<!DOCTYPE rss [<!ENTITY private 'injected'>]><rss version='2.0'><channel>&private;</channel></rss>",
        "<!DOCTYPE rss [<!ENTITY private 'injected'>]><rss version='2.0'><channel>&private;</channel></rss>".encode(
            "utf-16"
        ),
    ],
)
async def test_rsshub_discards_damaged_or_entity_bearing_feeds(xml: bytes) -> None:
    with pytest.raises(ValueError):
        parse_feed(xml)

    clock = RealClock()
    provider = RSSHubFeedProvider(
        RSSHUB_URL,
        clock=clock,
        clock_mode=ClockMode.REAL,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=xml)),
    )
    try:
        assert await provider.fetch("events") == ()
    finally:
        await provider.close()
        await clock.close()


@pytest.mark.asyncio
async def test_rsshub_stops_reading_and_closes_an_oversized_stream() -> None:
    class Oversized(httpx.AsyncByteStream):
        read = 0
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            for _ in range(4):
                self.read += 1
                yield b"x" * (MAX_PAYLOAD_BYTES // 2)

        async def aclose(self) -> None:
            self.closed = True

    response = Oversized()
    clock = RealClock()
    provider = RSSHubFeedProvider(
        RSSHUB_URL,
        clock=clock,
        clock_mode=ClockMode.REAL,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=response)),
    )
    try:
        assert await provider.fetch("events") == ()
        assert response.read == 3
        assert response.closed
    finally:
        await provider.close()
        await clock.close()


@pytest.mark.asyncio
async def test_external_timeouts_use_the_clock_for_the_entire_body(location: LocationSpec) -> None:
    clock = SimClock(START)
    await clock.advance(timedelta())

    closed: set[str] = set()
    returned: list[tuple[Weather, tuple[FeedItem, ...], datetime]] = []

    class SlowBody(httpx.AsyncByteStream):
        def __init__(self, host: str) -> None:
            self.host = host

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"first chunk"
            await clock.sleep_until(clock.now() + timedelta(days=1))
            pytest.fail("HTTP body continued past the total deadline")

        async def aclose(self) -> None:
            closed.add(self.host)

    def slow_body(request: httpx.Request) -> httpx.Response:
        assert request.extensions["timeout"] == dict(connect=2.0, read=2.0, write=2.0, pool=2.0)
        return httpx.Response(200, stream=SlowBody(request.url.host))

    weather = OpenMeteoWeatherProvider(
        location,
        clock=clock,
        clock_mode=ClockMode.SIM,
        timeout_seconds=2,
        transport=httpx.MockTransport(slow_body),
    )
    feed = RSSHubFeedProvider(
        RSSHUB_URL,
        clock=clock,
        clock_mode=ClockMode.SIM,
        timeout_seconds=2,
        transport=httpx.MockTransport(slow_body),
    )

    async def fetch() -> None:
        weather_task = clock.spawn(weather.weather_for_day(DAY), name="weather timeout")
        feed_task = clock.spawn(feed.fetch("events"), name="feed timeout")
        returned.append((await weather_task.join(), await feed_task.join(), clock.now()))

    try:
        clock.spawn(fetch(), name="external deadline test")
        await clock.advance(timedelta(seconds=1))
        assert returned == []
        await clock.advance(timedelta(seconds=1))
        assert returned == [(fallback_weather(location, DAY), (), START + timedelta(seconds=2))]
        assert closed == {"api.open-meteo.com", "feeds.invalid"}
    finally:
        await weather.close()
        await feed.close()
        await clock.close()


@pytest.mark.parametrize(
    ("simulated", "mode", "allow_network"),
    [
        (True, ClockMode.REAL, True),
        (False, ClockMode.SIM, True),
        (False, ClockMode.REAL, False),
    ],
)
def test_external_providers_refuse_real_transport_before_client_creation(
    monkeypatch: pytest.MonkeyPatch,
    location: LocationSpec,
    simulated: bool,
    mode: ClockMode,
    allow_network: bool,
) -> None:
    def forbid_client(*args: object, **kwargs: object) -> None:
        pytest.fail("offline adapter tried to create a real HTTP client")

    monkeypatch.setattr(httpx, "AsyncClient", forbid_client)
    clock = SimClock(START) if simulated else RealClock()
    with pytest.raises(ExternalNetworkDisabled):
        OpenMeteoWeatherProvider(
            location, clock=clock, clock_mode=mode, allow_network=allow_network
        )
    with pytest.raises(ExternalNetworkDisabled):
        RSSHubFeedProvider(RSSHUB_URL, clock=clock, clock_mode=mode, allow_network=allow_network)
