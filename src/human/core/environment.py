from enum import StrEnum


class ClockMode(StrEnum):
    SIM = "sim"
    REAL = "real"


class Environment(StrEnum):
    SANDBOX = "sandbox"
    REHEARSAL = "rehearsal"
    QQ_ACCEPTANCE = "qq_acceptance"
    PRODUCTION = "production"

    @property
    def clock_mode(self) -> ClockMode:
        return ClockMode.SIM if self is Environment.SANDBOX else ClockMode.REAL
