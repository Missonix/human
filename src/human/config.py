"""TOML configuration and credentials from process settings."""

import os
import tomllib
from pathlib import Path

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    ValidationError,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

from human.core.environment import ClockMode, Environment
from human.core.errors import ConfigError

_SOURCE_ROOT = Path(__file__).resolve().parents[2]
_ROOT = _SOURCE_ROOT if (_SOURCE_ROOT / "pyproject.toml").is_file() else Path.cwd()
DEFAULT_CONFIG = _ROOT / "config/sandbox.toml"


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


class Config(_ConfigModel):
    environment: Environment
    character: str = Field(min_length=1)
    clock: ClockConfig
    random: RandomConfig = Field(default_factory=RandomConfig)
    database: DatabaseConfig
    channels: ChannelsConfig = Field(default_factory=ChannelsConfig)
    _database_password: SecretStr | None = PrivateAttr(default=None)

    def model_post_init(self, __context: object) -> None:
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

    def require_database_password(self) -> SecretStr:
        if self._database_password is None or not self._database_password.get_secret_value():
            raise ConfigError(f"缺少数据库密码，请设置 {_password_variable(self.environment)}。")
        return self._database_password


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
    HUMAN_PG_ADMIN_DSN: SecretStr | None = Field(default=None, exclude=True, repr=False)


def _load_credentials[Settings: _SecretSettings](
    settings: type[Settings],
    read_dotenv: bool,
) -> Settings:
    try:
        return settings(env_file=_ROOT / ".env" if read_dotenv else None)
    except (ValueError, SettingsError, OSError):
        raise ConfigError("无法加载数据库凭证，请检查环境变量和项目的本地配置。") from None


def admin_credentials(*, read_dotenv: bool = True) -> tuple[SecretStr | None, SecretStr | None]:
    credentials = _load_credentials(_AdminCredentials, read_dotenv)
    return credentials.POSTGRES_PASSWORD, credentials.HUMAN_PG_ADMIN_DSN


def load_config(path: Path | None = None, *, read_dotenv: bool = True) -> Config:
    path = path or Path(os.environ.get("HUMAN_CONFIG") or DEFAULT_CONFIG)
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except (OSError, ValueError):
        raise ConfigError(
            "无法读取 TOML 配置，请检查 --config 或 HUMAN_CONFIG 指向的文件。"
        ) from None

    try:
        config = Config.model_validate(data)
    except ValidationError as exc:
        # Validation messages can contain the original TOML input, including accidental secrets.
        details = exc.errors(include_input=False, include_context=False, include_url=False)
        if any(error["type"] == "extra_forbidden" for error in details):
            raise ConfigError("配置含有未知字段，请按 config 下的示例检查字段名。") from None
        raise ConfigError("配置有缺失字段或值的格式不正确，请参考 config 下的示例。") from None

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
