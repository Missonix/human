from enum import StrEnum


class EventType(StrEnum):
    DB_CREATED = "system.db_created"
    MIGRATED = "system.migrated"
