"""Relationship signal names and guidance shared by model request builders."""

from human.core.relationship import SignalKind

_MODEL_SIGNAL_MEANINGS = {
    SignalKind.REMEMBERED_HER: "记得她说过的细节",
    SignalKind.COMPANIONSHIP: "主动陪伴",
    SignalKind.EMPATHY_SUPPORT: "理解或支持对方",
    SignalKind.SHARED_EXPERIENCE: "有共同的经历",
    SignalKind.HUMOR_CLICK: "幽默合拍",
    SignalKind.PROMISE_FULFILLED: "兑现约定",
    SignalKind.PRAISE_FLATTERY: "夸奖或讨好",
    SignalKind.APOLOGY: "为具体事情道歉",
    SignalKind.BUSY_NOTICE: "提前报备一段忙碌时间",
    SignalKind.PERFUNCTORY: "明显敷衍",
    SignalKind.PROMISE_BROKEN: "违反明确的约定",
    SignalKind.BOUNDARY_PUSH: "试探或越过明确界限",
    SignalKind.BETRAYAL: "背弃已建立的信任",
    SignalKind.ROMANTIC_ADVANCE: "主动表达暧昧或恋爱意向",
    SignalKind.MUTUAL_SPARK: "有双方好感或感情确认的明确依据",
    SignalKind.BREAKUP: "明确结束感情关系",
}

CHAT_ALLOWED_SIGNAL_KINDS = frozenset(_MODEL_SIGNAL_MEANINGS)
DIGEST_ALLOWED_SIGNAL_KINDS = CHAT_ALLOWED_SIGNAL_KINDS

BUSY_NOTICE_GUIDANCE = (
    "记录 busy_notice 时填写带时区的截止时间 busy_until（例如 2026-12-04T23:00:00+08:00）。"
    "busy_mode 可选，默认 merge（合并报备时间）。对方明确更改时可以用 replace 替换。"
)


def describe_signal_kinds(allowed: frozenset[SignalKind]) -> str:
    return "、".join(
        f"{kind.value}（{meaning}）"
        for kind, meaning in _MODEL_SIGNAL_MEANINGS.items()
        if kind in allowed
    )
