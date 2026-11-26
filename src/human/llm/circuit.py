from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from human.config import CircuitConfig
from human.core.errors import CircuitOpen
from human.core.events import EventType


@dataclass(frozen=True)
class CircuitTicket:
    generation: int
    probe: bool


@dataclass(frozen=True)
class CircuitEvent:
    type: EventType
    reason: str
    consecutive_failures: int


class Circuit:
    def __init__(self, config: CircuitConfig) -> None:
        self._config = config
        self._generation = 0
        self._failures = 0
        self._cooldown = config.cooldown_seconds
        self._open_until: datetime | None = None
        self._probing = False

    def prepare(self, now: datetime) -> CircuitTicket:
        if self._open_until is None:
            return CircuitTicket(self._generation, probe=False)
        self.check(now)
        self._probing = True
        return CircuitTicket(self._generation, probe=True)

    def admit(self, prepared: CircuitTicket, now: datetime) -> CircuitTicket:
        if prepared.generation == self._generation:
            return prepared
        return self.prepare(now)

    def check(self, now: datetime) -> None:
        if self._open_until is not None and (now < self._open_until or self._probing):
            raise CircuitOpen()

    def release(self, ticket: CircuitTicket) -> None:
        if ticket.probe and ticket.generation == self._generation:
            self._probing = False

    def settle(
        self,
        ticket: CircuitTicket,
        outcome: Literal["gateway", "auth", "response"],
        now: datetime,
    ) -> CircuitEvent | None:
        already_open = self._open_until is not None
        if outcome == "auth":
            if already_open and (not ticket.probe or ticket.generation != self._generation):
                return None
        elif ticket.generation != self._generation:
            return None
        if outcome == "response":
            previous_failures, self._failures = self._failures, 0
            if ticket.probe:
                self._generation += 1
                self._open_until = None
                self._probing = False
                self._cooldown = self._config.cooldown_seconds
                return CircuitEvent(
                    EventType.LLM_CIRCUIT_CLOSED, "probe_succeeded", previous_failures
                )
            return None

        if outcome == "gateway":
            self._failures += 1
            if self._failures < self._config.failure_threshold and not ticket.probe:
                return None
        if already_open and ticket.probe:
            self._cooldown = min(self._cooldown * 2, self._config.cooldown_max_seconds)
        self._generation += 1
        self._open_until = now + timedelta(seconds=self._cooldown)
        self._probing = False
        if outcome == "auth" and already_open:
            return None
        reason = "auth" if outcome == "auth" else "probe_failed" if ticket.probe else "gateway"
        return CircuitEvent(EventType.LLM_CIRCUIT_OPENED, reason, self._failures)
