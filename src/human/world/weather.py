"""Daily weather from the character pack or the Open-Meteo forecast API."""

from datetime import date
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from human.core.clock import TZ, Clock
from human.core.environment import ClockMode
from human.persona.pack import LocationSpec
from human.world._external_http import ExternalHTTP

_FORECAST_URL = httpx.URL("https://api.open-meteo.com/v1/forecast")


class Weather(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    day: date
    temperature_c: FiniteFloat = Field(ge=-100, le=65)
    precipitation_mm: FiniteFloat = Field(ge=0)
    source: Literal["fallback", "open_meteo"] = "fallback"


def fallback_weather(location: LocationSpec, day: date) -> Weather:
    monthly = location.monthly_fallback_weather[day.month]
    return Weather(
        day=day, temperature_c=monthly.temperature_c, precipitation_mm=monthly.precipitation_mm
    )


class _DailyForecast(BaseModel):
    model_config = ConfigDict(strict=True)

    time: list[date]
    temperature_2m_mean: list[FiniteFloat | None]
    precipitation_sum: list[Annotated[FiniteFloat, Field(ge=0, le=10_000)] | None]

    def for_day(self, day: date) -> Weather:
        if len(self.time) != len(self.temperature_2m_mean) or len(self.time) != len(
            self.precipitation_sum
        ):
            raise ValueError("天气日期与数值序列长度不一致")
        if self.time.count(day) != 1:
            raise ValueError("天气响应须包含唯一的查询日期")
        index = self.time.index(day)
        temperature = self.temperature_2m_mean[index]
        precipitation = self.precipitation_sum[index]
        if temperature is None or precipitation is None:
            raise ValueError("查询日期缺少天气数值")
        return Weather(
            day=day, temperature_c=temperature, precipitation_mm=precipitation, source="open_meteo"
        )


class _ForecastResponse(BaseModel):
    daily: _DailyForecast


class OpenMeteoWeatherProvider:
    def __init__(
        self,
        location: LocationSpec,
        *,
        clock: Clock,
        clock_mode: ClockMode,
        allow_network: bool = False,
        timeout_seconds: float = 5.0,
        transport: httpx.MockTransport | None = None,
    ) -> None:
        self._location = location
        self._http = ExternalHTTP(
            clock,
            clock_mode=clock_mode,
            allow_network=allow_network,
            timeout_seconds=timeout_seconds,
            transport=transport,
        )

    async def weather_for_day(self, day: date) -> Weather:
        url = _FORECAST_URL.copy_merge_params(
            {
                "latitude": self._location.latitude,
                "longitude": self._location.longitude,
                "daily": "temperature_2m_mean,precipitation_sum",
                "timezone": TZ.key,
                "start_date": day.isoformat(),
                "end_date": day.isoformat(),
            }
        )
        try:
            payload = await self._http.read(url)
            return _ForecastResponse.model_validate_json(payload).daily.for_day(day)
        except (httpx.HTTPError, TimeoutError, ValueError):
            return fallback_weather(self._location, day)

    async def close(self) -> None:
        await self._http.close()
