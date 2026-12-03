"""TOML configuration and credentials from process settings."""

import os
import tomllib
from datetime import time
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal
from unicodedata import normalize

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    StringConstraints,
    ValidationError,
    ValidationInfo,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

from human.core.environment import ClockMode, Environment
from human.core.errors import ConfigError
from human.llm.embedder import (
    BGE_M3_DIMENSION,
    BGE_M3_FINGERPRINT,
    BGE_M3_MODEL_FILE,
    BGE_M3_NORMALIZED,
    BGE_M3_OUTPUT_NAME,
    BGE_M3_POOLING,
    BGE_M3_REPO_ID,
    BGE_M3_REVISION,
)
from human.persona import CharacterPack, CharacterPackError, load_character
from human.promises.dates import PromiseDateRules
from human.world.feeds import rsshub_base_url, rsshub_route_url

_SOURCE_ROOT = Path(__file__).resolve().parents[2]
_ROOT = _SOURCE_ROOT if (_SOURCE_ROOT / "pyproject.toml").is_file() else Path.cwd()
DEFAULT_CONFIG = _ROOT / "config/sandbox.toml"
TEST_PREFIX = "human_test_"
CREATING_SUFFIX = "__creating"
_MAX_DATABASE_NAME_BYTES = 63 - len(CREATING_SUFFIX)
_DEFAULT_LLM_FILE = Path("llm.toml")
_DEFAULT_RUNTIME_FILE = Path("runtime.toml")
_OPENDESIGN_KEY = "OPENDESIGN_API_KEY"


def _password_variable(environment: Environment) -> str:
    return f"HUMAN_DB_PASSWORD_{environment.value.upper()}"


class _ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClockConfig(_ConfigModel):
    mode: ClockMode
    start: AwareDatetime | None = None


class RandomConfig(_ConfigModel):
    seed: int | None = None


class DatabaseConfig(_ConfigModel):
    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    name: str = Field(min_length=1)
    user: str = Field(min_length=1)

    @field_validator("name", "user")
    @classmethod
    def _valid_identifier(cls, value: str) -> str:
        if "\x00" in value or len(value.encode("utf-8")) > 63:
            raise ValueError("数据库名和账号必须是有效的 PostgreSQL 标识符，最多 63 字节。")
        return value


class QQConfig(_ConfigModel):
    enabled: bool = False
    credential_dir: Path | None = None


class ChannelsConfig(_ConfigModel):
    qq: QQConfig = Field(default_factory=QQConfig)


type Vendor = Literal[
    "deepseek", "glm", "minimax", "hunyuan", "anthropic", "openai", "moonshot", "xiaomi"
]
type Cost = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
type PositiveSeconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
type NonnegativeSeconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class DurationRange(_ConfigModel):
    minimum: NonnegativeSeconds
    maximum: NonnegativeSeconds

    def model_post_init(self, __context: object) -> None:
        if self.maximum < self.minimum:
            raise ValueError("时间范围的最大值不能小于最小值。")


class ClassWindow(_ConfigModel):
    weekdays: tuple[Annotated[int, Field(ge=0, le=6)], ...]
    start: time
    end: time

    def model_post_init(self, __context: object) -> None:
        if not self.weekdays or self.start.tzinfo or self.end.tzinfo or self.start >= self.end:
            raise ValueError("课表需要星期和当天有效的北京时间区间。")


type PositiveCount = Annotated[int, Field(ge=1, strict=True)]
type NonnegativeCount = Annotated[int, Field(ge=0, strict=True)]


class MemoryEvolutionConfig(_ConfigModel):
    term_private_adopt_exposures: PositiveCount = 3
    term_private_adopt_sessions: PositiveCount = 2
    term_public_adopt_sources: PositiveCount = 2
    term_weekly_adopt_cap: NonnegativeCount = 3
    term_prompt_max_items: NonnegativeCount = 3
    term_session_gap_minutes: PositiveCount = 30
    term_cooldown_hours: PositiveCount = 24
    term_fade_days: PositiveCount = 30
    term_reactivate_exposures: PositiveCount = 2
    person_promote_sessions: PositiveCount = 2
    person_promote_mentions: PositiveCount = 2
    person_weekly_promote_cap: NonnegativeCount = 10


type SocialHours = Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)]
type SocialScore = Annotated[float, Field(ge=0, le=100, strict=True)]
type AffectionScore = Annotated[float, Field(ge=-100, le=100, strict=True)]
type NegativeAffection = Annotated[float, Field(ge=-100, le=0, strict=True)]
type SocialFraction = Annotated[float, Field(gt=0, le=1, strict=True)]
type MoodThreshold = Annotated[float, Field(ge=-1, le=1, strict=True)]
type OffensePhrase = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class StageScores(_ConfigModel):
    familiarity: SocialScore
    affection: AffectionScore
    trust: SocialScore


class StageThreshold(_ConfigModel):
    promote: StageScores
    retain: StageScores

    def model_post_init(self, __context: object) -> None:
        if not (
            self.promote.familiarity > self.retain.familiarity
            and self.promote.affection > self.retain.affection
            and self.promote.trust > self.retain.trust
        ):
            raise ValueError("各维度的晋升门槛必须高于回退门槛。")


class SocialStagesConfig(_ConfigModel):
    acquaintance: StageThreshold = StageThreshold(
        promote=StageScores(familiarity=18, affection=8, trust=20),
        retain=StageScores(familiarity=10, affection=2, trust=15),
    )
    friend: StageThreshold = StageThreshold(
        promote=StageScores(familiarity=42, affection=30, trust=36),
        retain=StageScores(familiarity=33, affection=20, trust=30),
    )
    close_friend: StageThreshold = StageThreshold(
        promote=StageScores(familiarity=65, affection=55, trust=58),
        retain=StageScores(familiarity=55, affection=43, trust=48),
    )
    romantic_ambiguous: StageThreshold = StageThreshold(
        promote=StageScores(familiarity=70, affection=70, trust=65),
        retain=StageScores(familiarity=65, affection=56, trust=54),
    )
    dating: StageThreshold = StageThreshold(
        promote=StageScores(familiarity=75, affection=78, trust=72),
        retain=StageScores(familiarity=70, affection=64, trust=60),
    )
    cold_enter_affection: NegativeAffection = -15
    cold_exit_affection: NegativeAffection = -5
    disgusted_enter_affection: NegativeAffection = -45
    disgusted_exit_affection: NegativeAffection = -30
    blocked_enter_affection: NegativeAffection = -75
    cold_reconcile_hours: SocialHours = 24
    cold_reconcile_positive_days: Annotated[int, Field(ge=2, strict=True)] = 2
    romantic_qualifying_days: PositiveCount = 7

    def model_post_init(self, __context: object) -> None:
        if not (
            self.blocked_enter_affection
            < self.disgusted_enter_affection
            < self.disgusted_exit_affection
            < self.cold_enter_affection
            < self.cold_exit_affection
        ):
            raise ValueError("负向关系阶段的进入和退出门槛必须依次升高。")
        stages = (
            self.acquaintance,
            self.friend,
            self.close_friend,
            self.romantic_ambiguous,
            self.dating,
        )
        for lower, higher in zip(stages, stages[1:], strict=False):
            for old, new in ((lower.promote, higher.promote), (lower.retain, higher.retain)):
                if not (
                    old.familiarity <= new.familiarity
                    and old.affection <= new.affection
                    and old.trust <= new.trust
                    and old != new
                ):
                    raise ValueError("正向关系阶段的门槛必须随阶段升高。")


class SocialFlatteryConfig(_ConfigModel):
    window_days: PositiveCount = 7
    decay_per_use: Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)] = 0.25
    min_multiplier: SocialFraction = 0.05
    affection_cap: SocialScore = 16.0


class SocialBetrayalConfig(_ConfigModel):
    post_ratio: SocialFraction = 0.30
    guarded_ratio: SocialFraction = 0.50
    guarded_days: Annotated[int, Field(ge=30, strict=True)] = 30
    guarded_recovery_scale: Annotated[float, Field(gt=0, lt=1, strict=True)] = 0.85
    later_recovery_ratio_per_day: SocialFraction = 0.002

    def model_post_init(self, __context: object) -> None:
        if not self.post_ratio <= self.guarded_ratio <= 0.50:
            raise ValueError("背叛后的即时上限不能超过保护期上限，保护期上限最多为原上限的一半。")
        early_daily_ratio = (
            (self.guarded_ratio - self.post_ratio) / self.guarded_days * self.guarded_recovery_scale
        )
        if 0 < early_daily_ratio < self.later_recovery_ratio_per_day:
            raise ValueError("保护期后的信任上限恢复速度不能超过保护期内的速度。")


class NeglectStageConfig(_ConfigModel):
    min_hours: SocialHours
    weight: Annotated[float, Field(gt=0, le=100, strict=True)]


class SocialNeglectConfig(_ConfigModel):
    ratio: Annotated[float, Field(ge=1, strict=True, allow_inf_nan=False)] = 2.0
    initial_contact_hours: SocialHours = 168
    baseline_smoothing: SocialFraction = 0.25
    contact_session_gap_hours: SocialHours = 4
    daily_affection_penalty: Annotated[float, Field(gt=0, le=100, strict=True)] = 9.0
    cold_after_billable_hours: SocialHours = 96
    acquaintance: NeglectStageConfig = NeglectStageConfig(min_hours=96, weight=0.4)
    friend: NeglectStageConfig = NeglectStageConfig(min_hours=72, weight=1.0)
    close_friend: NeglectStageConfig = NeglectStageConfig(min_hours=36, weight=1.2)
    romantic_ambiguous: NeglectStageConfig = NeglectStageConfig(min_hours=36, weight=1.6)
    dating: NeglectStageConfig = NeglectStageConfig(min_hours=36, weight=1.6)
    cold: NeglectStageConfig = NeglectStageConfig(min_hours=72, weight=0.25)

    def model_post_init(self, __context: object) -> None:
        stages = (
            self.acquaintance,
            self.friend,
            self.close_friend,
            self.romantic_ambiguous,
            self.dating,
        )
        if (
            any(
                lower.min_hours < higher.min_hours or lower.weight > higher.weight
                for lower, higher in zip(stages, stages[1:], strict=False)
            )
            or self.cold.weight >= self.acquaintance.weight
        ):
            raise ValueError("亲密时冷落门槛应更低、扣分更重，冷淡后应减轻续扣。")


class SocialApologyConfig(_ConfigModel):
    max_affection: SocialScore = 8.0
    max_trust: SocialScore = 3.0


class RelationshipSignalScore(_ConfigModel):
    familiarity: SocialScore = 0
    affection: AffectionScore = 0
    trust: AffectionScore = 0


class SocialSignalScoresConfig(_ConfigModel):
    remembered_her: RelationshipSignalScore = RelationshipSignalScore(
        familiarity=1, affection=4, trust=2
    )
    companionship: RelationshipSignalScore = RelationshipSignalScore(
        familiarity=2, affection=3, trust=2
    )
    empathy_support: RelationshipSignalScore = RelationshipSignalScore(
        familiarity=1, affection=6, trust=3
    )
    shared_experience: RelationshipSignalScore = RelationshipSignalScore(
        familiarity=3, affection=4, trust=2
    )
    humor_click: RelationshipSignalScore = RelationshipSignalScore(
        familiarity=1, affection=3, trust=1
    )
    promise_fulfilled: RelationshipSignalScore = RelationshipSignalScore(
        familiarity=1, affection=5, trust=5
    )
    praise_flattery: RelationshipSignalScore = RelationshipSignalScore(affection=1.5)
    apology: RelationshipSignalScore = RelationshipSignalScore(affection=8, trust=3)
    busy_notice: RelationshipSignalScore = RelationshipSignalScore()
    perfunctory: RelationshipSignalScore = RelationshipSignalScore(affection=-3, trust=-1)
    neglect: RelationshipSignalScore = RelationshipSignalScore()
    promise_broken: RelationshipSignalScore = RelationshipSignalScore(affection=-9, trust=-12)
    boundary_push: RelationshipSignalScore = RelationshipSignalScore(affection=-9, trust=-9)
    minor_offense: RelationshipSignalScore = RelationshipSignalScore(affection=-8, trust=-5)
    severe_abuse: RelationshipSignalScore = RelationshipSignalScore(affection=-35, trust=-22)
    betrayal: RelationshipSignalScore = RelationshipSignalScore(affection=-32)
    romantic_advance: RelationshipSignalScore = RelationshipSignalScore(
        familiarity=1, affection=2, trust=1
    )
    mutual_spark: RelationshipSignalScore = RelationshipSignalScore(
        familiarity=1, affection=6, trust=3
    )
    breakup: RelationshipSignalScore = RelationshipSignalScore(affection=-30, trust=-12)
    affection_decay: RelationshipSignalScore = RelationshipSignalScore()
    trust_recovery: RelationshipSignalScore = RelationshipSignalScore()

    @field_validator("*", mode="before")
    @classmethod
    def _apply_score_overrides(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, dict) and info.field_name is not None:
            default = cls.model_fields[info.field_name].default
            if isinstance(default, RelationshipSignalScore):
                return default.model_dump() | value
        return value

    def model_post_init(self, __context: object) -> None:
        zero = RelationshipSignalScore()
        if any(
            score != zero
            for score in (self.busy_notice, self.neglect, self.affection_decay, self.trust_recovery)
        ):
            raise ValueError("忙碌报备和由公式结算的信号必须使用零基础分。")
        praise = self.praise_flattery
        if praise.familiarity or praise.trust or praise.affection < 0:
            raise ValueError("讨好信号只允许非负的好感基础分。")


class StageAffectionBaselines(_ConfigModel):
    stranger: AffectionScore = 0
    acquaintance: AffectionScore = 12
    friend: AffectionScore = 32
    close_friend: AffectionScore = 60
    romantic_ambiguous: AffectionScore = 72
    dating: AffectionScore = 80
    cold: AffectionScore = -20
    disgusted: AffectionScore = -50
    blocked: AffectionScore = -80


class SocialAffectionDecayConfig(_ConfigModel):
    daily_rate: SocialFraction = 0.03
    baselines: StageAffectionBaselines = Field(default_factory=StageAffectionBaselines)


class SocialOffenseConfig(_ConfigModel):
    context_messages: Annotated[int, Field(ge=1, le=3, strict=True)] = 3
    max_attempts: Annotated[int, Field(ge=1, le=2, strict=True)] = 2
    timeout_seconds: Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)] = 8.0
    unfriend_delay_hours: SocialHours = 24
    cold_after_count: PositiveCount = 3
    cold_window_days: PositiveCount = 7
    severe_phrases: tuple[OffensePhrase, ...] = (
        "你去死",
        "去死吧",
        "你怎么不去死",
        "你这个废物",
        "你活着就是浪费",
        "你他妈的就是个废物",
        "你妈死了",
        "你全家死光",
        "傻逼",
        "你是个傻逼",
        "你就是个傻逼",
        "操你妈",
        "滚你妈的",
        "你个废物",
        "你就是个废物",
        "你去死吧",
        "你给我去死",
        "你全家去死",
        "滚去死",
    )
    threat_phrases: tuple[OffensePhrase, ...] = (
        "弄死你",
        "打死你",
        "砍死你",
        "杀了你",
        "捅死你",
        "揍死你",
    )
    minor_phrases: tuple[OffensePhrase, ...] = (
        "你真恶心",
        "你烦不烦",
        "你有病吧",
        "你闭嘴",
        "你真蠢",
        "你真没用",
        "滚开",
        "你怎么这么蠢",
    )
    banter_phrases: tuple[OffensePhrase, ...] = ("你是猪吗", "你是小猪吗")

    def model_post_init(self, __context: object) -> None:
        phrases = (
            self.severe_phrases + self.threat_phrases + self.minor_phrases + self.banter_phrases
        )
        normalized = {"".join(normalize("NFKC", phrase).casefold().split()) for phrase in phrases}
        if len(normalized) != len(phrases):
            raise ValueError("冒犯规则词组不能重复或跨类别冲突。")


class ReplyBudgetConfig(_ConfigModel):
    preferred_min: PositiveCount
    preferred_max: PositiveCount
    max_messages: PositiveCount

    def model_post_init(self, __context: object) -> None:
        if not self.preferred_min <= self.preferred_max <= self.max_messages:
            raise ValueError("建议回复条数区间必须在硬上限内。")


class SocialMoodConfig(_ConfigModel):
    valence_half_life_hours: SocialHours = 12
    calmness_half_life_hours: SocialHours = 6
    energy_half_life_hours: SocialHours = 8
    low_threshold: Annotated[float, Field(ge=-1, lt=0, strict=True)] = -0.35
    bright_threshold: Annotated[float, Field(gt=0, le=1, strict=True)] = 0.35
    slow_glance_multiplier: Annotated[float, Field(gt=1, strict=True, allow_inf_nan=False)] = 1.35
    bright_glance_multiplier: Annotated[float, Field(gt=0, lt=1, strict=True)] = 0.9
    reply_tense: ReplyBudgetConfig = ReplyBudgetConfig(
        preferred_min=1, preferred_max=1, max_messages=1
    )
    reply_low: ReplyBudgetConfig = ReplyBudgetConfig(
        preferred_min=1, preferred_max=2, max_messages=2
    )
    reply_normal: ReplyBudgetConfig = ReplyBudgetConfig(
        preferred_min=1, preferred_max=3, max_messages=3
    )
    reply_bright: ReplyBudgetConfig = ReplyBudgetConfig(
        preferred_min=2, preferred_max=4, max_messages=4
    )

    def model_post_init(self, __context: object) -> None:
        budgets = (self.reply_tense, self.reply_low, self.reply_normal, self.reply_bright)
        if any(
            smaller.preferred_min > larger.preferred_min
            or smaller.preferred_max > larger.preferred_max
            or smaller.max_messages > larger.max_messages
            for smaller, larger in zip(budgets, budgets[1:], strict=False)
        ):
            raise ValueError("回复条数预算必须随心情由低到高逐步放宽。")


class SocialProactiveConfig(_ConfigModel):
    per_person_daily_limit: NonnegativeCount = 1
    global_daily_limit: NonnegativeCount = 3
    cooldown_hours: SocialHours = 6
    unanswered_decay: Annotated[float, Field(gt=0, lt=1, strict=True)] = 0.4
    max_consecutive_unanswered: Annotated[int, Field(ge=1, le=2, strict=True)] = 2
    minimum_mood: MoodThreshold = -0.35
    minimum_willingness: SocialFraction = 0.20

    def model_post_init(self, __context: object) -> None:
        if self.per_person_daily_limit > self.global_daily_limit:
            raise ValueError("个人主动日上限不能大于全局日上限。")


class SocialConfig(_ConfigModel):
    stages: SocialStagesConfig = Field(default_factory=SocialStagesConfig)
    flattery: SocialFlatteryConfig = Field(default_factory=SocialFlatteryConfig)
    betrayal: SocialBetrayalConfig = Field(default_factory=SocialBetrayalConfig)
    neglect: SocialNeglectConfig = Field(default_factory=SocialNeglectConfig)
    apology: SocialApologyConfig = Field(default_factory=SocialApologyConfig)
    affection_decay: SocialAffectionDecayConfig = Field(default_factory=SocialAffectionDecayConfig)
    offense: SocialOffenseConfig = Field(default_factory=SocialOffenseConfig)
    mood: SocialMoodConfig = Field(default_factory=SocialMoodConfig)
    proactive: SocialProactiveConfig = Field(default_factory=SocialProactiveConfig)
    signal_scores: SocialSignalScoresConfig = Field(default_factory=SocialSignalScoresConfig)

    def model_post_init(self, __context: object) -> None:
        # Check the actual state transitions, including the lower rate after a downgrade.
        from human.social.scoring import validate_neglect_calibration

        validate_neglect_calibration(self)


class RuntimeConfig(_ConfigModel):
    sleep_at: time = time(1, 30)
    wake_at: time = time(8)
    classes: tuple[ClassWindow, ...] = ()
    class_glance_seconds: DurationRange = DurationRange(minimum=1200, maximum=1800)
    free_glance_seconds: DurationRange = DurationRange(minimum=60, maximum=300)
    read_quiet_seconds: NonnegativeSeconds = 60
    thinking_seconds: DurationRange = DurationRange(minimum=10, maximum=60)
    typing_jitter_seconds: NonnegativeSeconds = 0.5
    rethink_seconds: PositiveSeconds = 600
    read_receipt_retry_seconds: PositiveSeconds = 60
    reconcile_seconds: PositiveSeconds = 60
    send_timeout_seconds: PositiveSeconds = 10
    real_idle_seconds: PositiveSeconds = 30
    sim_idle_seconds: PositiveSeconds = 3600
    rsshub_base_url: str = "http://127.0.0.1:1200"
    rsshub_route: str = "/zhihu/hot"
    promise_max_chances: Annotated[int, Field(ge=1, strict=True)] = 3
    promise_max_interrupts: Annotated[int, Field(ge=0, strict=True)] = 3
    promise_forget_hours: PositiveCount = 48
    promise_retry_minutes: PositiveSeconds = 30
    promise_interrupt_minutes: PositiveSeconds = 10
    promise_dates: PromiseDateRules = Field(default_factory=PromiseDateRules)
    memory_evolution: MemoryEvolutionConfig = Field(default_factory=MemoryEvolutionConfig)
    social: SocialConfig = Field(default_factory=SocialConfig)

    @field_validator("rsshub_base_url")
    @classmethod
    def _valid_rsshub_base_url(cls, value: str) -> str:
        rsshub_base_url(value)
        return value

    @field_validator("rsshub_route")
    @classmethod
    def _valid_rsshub_route(cls, value: str) -> str:
        rsshub_route_url(value)
        return value

    def model_post_init(self, __context: object) -> None:
        if self.sleep_at.tzinfo or self.wake_at.tzinfo or self.sleep_at == self.wake_at:
            raise ValueError("睡眠区间需要两个不同的北京时间。")


class ProviderConfig(_ConfigModel):
    base_url: str = Field(min_length=1)
    max_concurrency: int = Field(ge=1)
    request_timeout_seconds: PositiveSeconds


class RetryConfig(_ConfigModel):
    max_gateway_retries: int = Field(ge=0)
    backoff_base_seconds: PositiveSeconds
    backoff_max_seconds: PositiveSeconds

    def model_post_init(self, __context: object) -> None:
        if self.backoff_base_seconds > self.backoff_max_seconds:
            raise ConfigError("LLM 退避初始时长不能大于最长时长。")


class CircuitConfig(_ConfigModel):
    failure_threshold: int = Field(ge=1)
    cooldown_seconds: PositiveSeconds
    cooldown_max_seconds: PositiveSeconds

    def model_post_init(self, __context: object) -> None:
        if self.cooldown_seconds > self.cooldown_max_seconds:
            raise ConfigError("LLM 熔断初始冷却时长不能大于最长时长。")


def _validate_budget_pair(soft: Decimal | None, hard: Decimal | None) -> None:
    if soft is not None and hard is not None and soft > hard:
        raise ConfigError("LLM 预算软上限不能大于硬上限。")


class BudgetConfig(_ConfigModel):
    daily_soft: Cost | None = None
    daily_hard: Cost | None = None
    monthly_soft: Cost | None = None
    monthly_hard: Cost | None = None

    def model_post_init(self, __context: object) -> None:
        _validate_budget_pair(self.daily_soft, self.daily_hard)
        _validate_budget_pair(self.monthly_soft, self.monthly_hard)


class PayloadConfig(_ConfigModel):
    retain_days: int = Field(ge=1)


class EmbedderConfig(_ConfigModel):
    dimension: int = Field(default=BGE_M3_DIMENSION, ge=1)
    repo_id: str = BGE_M3_REPO_ID
    revision: str = BGE_M3_REVISION
    model_file: str = BGE_M3_MODEL_FILE
    output_name: str = BGE_M3_OUTPUT_NAME
    pooling: str = BGE_M3_POOLING
    normalized: bool = BGE_M3_NORMALIZED
    fingerprint: str = BGE_M3_FINGERPRINT
    cache_dir: Path | None = None
    local_files_only: bool = True
    specific_model_path: Path | None = None

    def model_post_init(self, __context: object) -> None:
        if (
            self.dimension,
            self.repo_id,
            self.revision,
            self.model_file,
            self.output_name,
            self.pooling,
            self.normalized,
            self.fingerprint,
        ) != (
            BGE_M3_DIMENSION,
            BGE_M3_REPO_ID,
            BGE_M3_REVISION,
            BGE_M3_MODEL_FILE,
            BGE_M3_OUTPUT_NAME,
            BGE_M3_POOLING,
            BGE_M3_NORMALIZED,
            BGE_M3_FINGERPRINT,
        ):
            raise ConfigError("[embedder] 必须使用 M4 锁定的 bge-m3 模型规格和指纹。")


class ModelConfig(_ConfigModel):
    vendor: Vendor
    input_per_mtok: Cost
    cached_input_per_mtok: Cost
    output_per_mtok: Cost
    max_output_tokens: int = Field(ge=1)
    supports_images: bool
    min_reasoning_effort: Literal["none", "minimal", "low"] | None = None

    def effective_reasoning_effort(self, requested: str) -> str:
        minimum = self.min_reasoning_effort
        levels = ("none", "minimal", "low", "medium", "high")
        if (
            minimum is not None
            and minimum in levels
            and requested in levels
            and levels.index(requested) < levels.index(minimum)
        ):
            return minimum
        return requested


class ModelChoice(_ConfigModel):
    model: str = Field(min_length=1)
    reasoning_effort: str = Field(min_length=1)


class RouteConfig(ModelChoice):
    fallback: ModelChoice | None = None
    soft_limit_model: str | None = None
    max_tokens: int = Field(ge=1)
    deadline_seconds: PositiveSeconds
    temperature: dict[Vendor, float] = Field(default_factory=dict)
    daily_soft: Cost | None = None
    daily_hard: Cost | None = None

    def model_post_init(self, __context: object) -> None:
        _validate_budget_pair(self.daily_soft, self.daily_hard)
        maximum: dict[Vendor, int] = {
            "deepseek": 2,
            "glm": 1,
            "minimax": 1,
            "hunyuan": 2,
            "anthropic": 1,
            "openai": 2,
            "moonshot": 1,
            "xiaomi": 2,
        }
        for vendor, temperature in self.temperature.items():
            if not 0 <= temperature <= maximum[vendor]:
                raise ConfigError(
                    f"LLM 路由的 {vendor} temperature 必须在 0–{maximum[vendor]} 范围内。"
                )

    def requested_reasoning_effort(self, model_override: str | None) -> str:
        """Use the fallback effort when the fallback model is selected explicitly."""
        if self.fallback is not None and model_override == self.fallback.model:
            return self.fallback.reasoning_effort
        return self.reasoning_effort


class LLMConfig(_ConfigModel):
    provider: ProviderConfig
    retry: RetryConfig
    circuit: CircuitConfig
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    payloads: PayloadConfig
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    models: dict[str, ModelConfig] = Field(min_length=1)
    routes: dict[str, RouteConfig] = Field(min_length=1)

    def model_post_init(self, __context: object) -> None:
        for name, route in self.routes.items():
            choices = [route.model]
            if route.fallback is not None:
                choices.append(route.fallback.model)
            if route.soft_limit_model is not None:
                choices.append(route.soft_limit_model)
            for choice in choices:
                model = self.models.get(choice)
                if model is None:
                    raise ConfigError("LLM 路由引用了模型表中不存在的模型。")
                if route.max_tokens > model.max_output_tokens:
                    raise ConfigError("LLM 路由 max_tokens 超过了所用模型的输出上限。")
                if name == "vision" and not model.supports_images:
                    raise ConfigError("LLM vision 路由的模型必须支持图片。")


class _EnvironmentConfig(_ConfigModel):
    environment: Environment
    character: str = Field(min_length=1)
    clock: ClockConfig
    random: RandomConfig = Field(default_factory=RandomConfig)
    database: DatabaseConfig
    channels: ChannelsConfig = Field(default_factory=ChannelsConfig)
    llm_config: Path = _DEFAULT_LLM_FILE
    runtime_config: Path = _DEFAULT_RUNTIME_FILE
    _character_root: Path | None = PrivateAttr(default=None)

    @property
    def character_root(self) -> Path | None:
        return self._character_root

    @property
    def character_pack(self) -> CharacterPack:
        try:
            return load_character(self.character, character_root=self.character_root)
        except CharacterPackError as error:
            raise ConfigError(f"config.character 无法加载角色包：{error}") from error

    def model_post_init(self, __context: object) -> None:
        self._character_root = __context if isinstance(__context, Path) else None
        _ = self.character_pack
        if self.clock.mode != self.environment.clock_mode:
            raise ConfigError(
                f"{self.environment.value} 环境必须使用 {self.environment.clock_mode.value} 时钟。"
                "请修改配置中的 clock.mode。"
            )
        if self.clock.mode == ClockMode.REAL and (
            self.clock.start is not None or self.random.seed is not None
        ):
            raise ConfigError("真实时钟不能设置 clock.start 或 random.seed，请删除这两个配置项。")
        if self.channels.qq.enabled:
            if self.environment not in {Environment.QQ_ACCEPTANCE, Environment.PRODUCTION}:
                raise ConfigError("只有 QQ 验收和正式环境可以开启 QQ，请关闭 channels.qq.enabled。")
            if self.channels.qq.credential_dir is None:
                raise ConfigError("开启 QQ 需要设置 channels.qq.credential_dir。")


class Config(_EnvironmentConfig):
    llm: LLMConfig
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    _database_password: SecretStr | None = PrivateAttr(default=None)
    _read_dotenv: bool = PrivateAttr(default=False)

    def require_database_password(self) -> SecretStr:
        if self._database_password is None or not self._database_password.get_secret_value():
            raise ConfigError(f"缺少数据库密码，请设置 {_password_variable(self.environment)}。")
        return self._database_password

    def require_opendesign_api_key(self) -> SecretStr:
        process_key = os.environ.get(_OPENDESIGN_KEY)
        key: SecretStr | None
        if process_key is not None:
            key = SecretStr(process_key)
        elif self._read_dotenv:
            key = _load_credentials(_OpenDesignCredentials, self._read_dotenv).OPENDESIGN_API_KEY
        else:
            key = None
        if key is None or not key.get_secret_value():
            raise ConfigError("缺少 OpenDesign 凭证，请设置 OPENDESIGN_API_KEY。")
        return key


class _SecretSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", case_sensitive=True)

    def __init__(self, *, env_file: Path | None) -> None:
        super().__init__(_env_file=env_file)


class _DatabaseCredentials(_SecretSettings):
    HUMAN_DB_PASSWORD_SANDBOX: SecretStr | None = Field(default=None, exclude=True, repr=False)
    HUMAN_DB_PASSWORD_REHEARSAL: SecretStr | None = Field(default=None, exclude=True, repr=False)
    HUMAN_DB_PASSWORD_QQ_ACCEPTANCE: SecretStr | None = Field(
        default=None, exclude=True, repr=False
    )
    HUMAN_DB_PASSWORD_PRODUCTION: SecretStr | None = Field(default=None, exclude=True, repr=False)


class _AdminCredentials(_SecretSettings):
    POSTGRES_PASSWORD: SecretStr | None = Field(default=None, exclude=True, repr=False)


class _OpenDesignCredentials(_SecretSettings):
    OPENDESIGN_API_KEY: SecretStr | None = Field(default=None, exclude=True, repr=False)


def validate_database_names(config: _EnvironmentConfig, *, for_test: bool = False) -> None:
    database = config.database
    if (
        not database.name
        or "\x00" in database.name
        or (len(database.name.encode("utf-8")) > _MAX_DATABASE_NAME_BYTES)
    ):
        raise ConfigError("数据库名必须有效且不超过 53 个 UTF-8 字节。")
    if database.name.endswith(CREATING_SUFFIX):
        raise ConfigError("数据库名不能以 __creating 结尾，该后缀专供临时库使用。")
    if not database.user or "\x00" in database.user or len(database.user.encode("utf-8")) > 63:
        raise ConfigError("数据库账号名必须有效且不超过 63 个 UTF-8 字节。")

    if for_test:
        if not all(name.startswith(TEST_PREFIX) for name in (database.name, database.user)):
            raise ConfigError("测试库名和账号都必须以 human_test_ 开头。")
        return
    if any(name.startswith(TEST_PREFIX) for name in (database.name, database.user)):
        raise ConfigError("human_test_ 是测试保留前缀，请使用当前环境的固定库名和账号。")
    expected = f"human_{config.environment.value}"
    if (database.name, database.user) != (expected, expected):
        raise ConfigError(f"此环境的数据库名和账号均须为 {expected}。")


def _load_credentials[Settings: _SecretSettings](
    settings: type[Settings],
    read_dotenv: bool,
) -> Settings:
    try:
        return settings(env_file=_ROOT / ".env" if read_dotenv else None)
    except (ValueError, SettingsError, OSError):
        raise ConfigError("无法加载凭证，请检查环境变量和项目的本地配置。") from None


def admin_password(*, read_dotenv: bool = True) -> SecretStr:
    process_password = os.environ.get("POSTGRES_PASSWORD")
    password = (
        SecretStr(process_password)
        if process_password is not None
        else _load_credentials(_AdminCredentials, read_dotenv).POSTGRES_PASSWORD
    )
    if password is None or not password.get_secret_value():
        raise ConfigError("缺少管理员凭证，请设置 POSTGRES_PASSWORD。")
    return password


def _load_llm_config(path: Path) -> LLMConfig:
    try:
        with path.open("rb") as file:
            data = tomllib.load(file, parse_float=Decimal)
    except (OSError, ValueError):
        raise ConfigError(
            "无法读取 LLM TOML 配置，请检查 llm_config 或同目录下的 llm.toml。"
        ) from None

    try:
        return LLMConfig.model_validate(data)
    except ValidationError as exc:
        details = exc.errors(include_input=False, include_context=False, include_url=False)
        if any(error["type"] == "extra_forbidden" for error in details):
            raise ConfigError("LLM 配置含有未知字段，请检查字段名。") from None
        raise ConfigError("LLM 配置有缺失字段或无效值，请参考 config/llm.toml。") from None


def _load_runtime_config(path: Path) -> RuntimeConfig:
    try:
        with path.open("rb") as file:
            return RuntimeConfig.model_validate(tomllib.load(file))
    except ValidationError as error:
        fields = {item["loc"] for item in error.errors(include_input=False, include_context=False)}
        if ("rsshub_base_url",) in fields:
            raise ConfigError(
                "RSSHub 需使用不含参数或片段的 HTTP 基址，请检查 rsshub_base_url。"
            ) from None
        if ("rsshub_route",) in fields:
            raise ConfigError("RSSHub 路由必须位于配置的基址内，请检查 rsshub_route。") from None
        if any(field and field[0] == "social" for field in fields):
            raise ConfigError(
                "运行时 [social] 配置有未知字段或无效值，请检查 runtime.toml。"
            ) from None
        raise ConfigError("无法加载运行时配置，请检查 runtime_config 和 runtime.toml。") from None
    except (OSError, ValueError):
        raise ConfigError("无法加载运行时配置，请检查 runtime_config 和 runtime.toml。") from None


def load_config(
    path: Path | None = None,
    *,
    read_dotenv: bool = True,
    for_test: bool = False,
    character_root: Path | None = None,
) -> Config:
    path = path or Path(os.environ.get("HUMAN_CONFIG") or DEFAULT_CONFIG)
    if character_root is None and (external := os.environ.get("HUMAN_CHARACTER_ROOT")):
        character_root = Path(external)
    if character_root is not None:
        character_root = character_root.resolve()
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except (OSError, ValueError):
        raise ConfigError(
            "无法读取 TOML 配置，请检查 --config 或 HUMAN_CONFIG 指向的文件。"
        ) from None

    try:
        environment = _EnvironmentConfig.model_validate(data, context=character_root)
    except ValidationError as exc:
        # Validation messages can contain the original TOML input, including accidental secrets.
        details = exc.errors(include_input=False, include_context=False, include_url=False)
        if any(error["type"] == "extra_forbidden" for error in details):
            raise ConfigError("配置含有未知字段，请按 config 下的示例检查字段名。") from None
        raise ConfigError("配置有缺失字段或值的格式不正确，请参考 config 下的示例。") from None

    validate_database_names(environment, for_test=for_test)
    config_directory = path.absolute().parent
    llm = _load_llm_config(config_directory / environment.llm_config)
    runtime = _load_runtime_config(config_directory / environment.runtime_config)
    config = Config.model_validate(
        {**environment.model_dump(), "llm": llm, "runtime": runtime},
        context=environment.character_root,
    )
    config._read_dotenv = read_dotenv
    directory = config.channels.qq.credential_dir
    if directory is not None and not directory.is_absolute():
        qq = config.channels.qq.model_copy(
            update={"credential_dir": path.absolute().parent / directory}
        )
        config = config.model_copy(
            update={"channels": config.channels.model_copy(update={"qq": qq})}
        )
    variable = _password_variable(config.environment)
    process_password = os.environ.get(variable)
    if process_password is not None:
        config._database_password = SecretStr(process_password)
    elif read_dotenv:
        credentials = _load_credentials(_DatabaseCredentials, read_dotenv)
        config._database_password = getattr(credentials, variable, None)
    return config
