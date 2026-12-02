"""HTTP transport shared by the optional world providers."""

from datetime import timedelta
from math import isfinite

import httpx

from human.core.clock import Clock, SimClock
from human.core.environment import ClockMode

MAX_PAYLOAD_BYTES = 1024 * 1024


class ExternalNetworkDisabled(RuntimeError):
    """Real world HTTP was requested without an online real-clock runtime."""


class ExternalHTTP:
    def __init__(
        self,
        clock: Clock,
        *,
        clock_mode: ClockMode,
        allow_network: bool,
        timeout_seconds: float,
        transport: httpx.MockTransport | None,
    ) -> None:
        if transport is None:
            if not allow_network or clock_mode != ClockMode.REAL or isinstance(clock, SimClock):
                raise ExternalNetworkDisabled("当前世界运行方式禁止真实外部 HTTP")
        elif not isinstance(transport, httpx.MockTransport):
            raise TypeError("外部感知的注入传输必须是 httpx.MockTransport")
        if not isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("HTTP 时限必须是有限正数")

        self._clock = clock
        self._timeout = timedelta(seconds=timeout_seconds)
        self._client = httpx.AsyncClient(
            transport=transport,
            timeout=timeout_seconds,
            trust_env=False,
            # Keep the byte limit independent of decompression expansion.
            headers={"Accept-Encoding": "identity"},
        )

    async def read(self, url: httpx.URL) -> bytes:
        deadline = self._clock.now() + self._timeout
        async with self._clock.timeout_at(deadline), self._client.stream("GET", url) as response:
            response.raise_for_status()
            if response.headers.get("Content-Encoding", "identity").strip().lower() != "identity":
                raise ValueError("外部响应未遵守无压缩请求")
            body = bytearray()
            async for data in response.aiter_bytes():
                if len(body) + len(data) > MAX_PAYLOAD_BYTES:
                    raise ValueError("外部响应超过 1 MiB")
                body.extend(data)
        return bytes(body)

    async def close(self) -> None:
        await self._client.aclose()
