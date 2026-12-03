"""Signal vocabulary shared by world events, model outputs and relationship scoring."""

from enum import StrEnum
from typing import Literal

type RomanticIntent = Literal["none", "decline", "accept_ambiguous", "accept_dating"]


class SignalKind(StrEnum):
    REMEMBERED_HER = "remembered_her"
    COMPANIONSHIP = "companionship"
    EMPATHY_SUPPORT = "empathy_support"
    SHARED_EXPERIENCE = "shared_experience"
    HUMOR_CLICK = "humor_click"
    PROMISE_FULFILLED = "promise_fulfilled"
    PRAISE_FLATTERY = "praise_flattery"
    APOLOGY = "apology"
    BUSY_NOTICE = "busy_notice"
    PERFUNCTORY = "perfunctory"
    NEGLECT = "neglect"
    PROMISE_BROKEN = "promise_broken"
    BOUNDARY_PUSH = "boundary_push"
    MINOR_OFFENSE = "minor_offense"
    SEVERE_ABUSE = "severe_abuse"
    BETRAYAL = "betrayal"
    ROMANTIC_ADVANCE = "romantic_advance"
    MUTUAL_SPARK = "mutual_spark"
    BREAKUP = "breakup"
    AFFECTION_DECAY = "affection_decay"
    TRUST_RECOVERY = "trust_recovery"
