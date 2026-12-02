from enum import StrEnum


class EventType(StrEnum):
    DB_CREATED = "system.db_created"
    MIGRATED = "system.migrated"
    LLM_CIRCUIT_OPENED = "llm.circuit_opened"
    LLM_CIRCUIT_CLOSED = "llm.circuit_closed"
    LLM_BUDGET_SOFT = "llm.budget_soft"
    LLM_BUDGET_HARD = "llm.budget_hard"
    LLM_BUDGET_CLEARED = "llm.budget_cleared"
    MODE_CHANGED = "life.mode_changed"
    THOUGHT_GAVE_UP = "life.thought_gave_up"
    CHAT_DECIDED = "life.chat_decided"
    KEY_FACT_CONFLICT = "life.key_fact_conflict"
    SEND_FAILED = "life.send_failed"
    PLAN_DATE_UNRESOLVED = "life.plan_date_unresolved"
    PROMISE_DATE_UNRESOLVED = "life.promise_date_unresolved"
    PROMISE_DEDUPLICATED = "life.promise_deduplicated"
    PROMISE_EXHAUSTED = "life.promise_exhausted"
