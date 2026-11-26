"""PostgreSQL connections. Callers use explicit transactions for grouped writes."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from psycopg import AsyncConnection, Error, errors
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import TupleRow

from human.config import Config, DatabaseConfig, admin_credentials
from human.core.environment import Environment
from human.core.errors import ConfigError, DatabaseUnavailable

_CONNECT_TIMEOUT = 5


def _connection_error(error: Error) -> DatabaseUnavailable:
    # libpq may report a startup failure without a SQLSTATE.
    if isinstance(error, errors.InsufficientPrivilege) or "CONNECT privilege" in str(error):
        return DatabaseUnavailable("这个账号不能连这个库，可能连错了环境。请检查库名和账号。")
    return DatabaseUnavailable()


@asynccontextmanager
async def connect(config: Config) -> AsyncIterator[AsyncConnection[TupleRow]]:
    database = config.database
    try:
        conn = await AsyncConnection.connect(
            host=database.host,
            port=database.port,
            dbname=database.name,
            user=database.user,
            password=config.require_database_password().get_secret_value(),
            connect_timeout=_CONNECT_TIMEOUT,
            autocommit=True,
        )
    except Error as error:
        raise _connection_error(error) from None
    except ValueError:
        raise DatabaseUnavailable() from None
    async with conn:
        yield conn


@asynccontextmanager
async def connect_admin(
    database: DatabaseConfig, *, dbname: str | None = None, read_dotenv: bool = True
) -> AsyncIterator[AsyncConnection[TupleRow]]:
    password, override = admin_credentials(read_dotenv=read_dotenv)
    try:
        if override is not None and override.get_secret_value():
            admin_dsn = override.get_secret_value()
            target = dbname or conninfo_to_dict(admin_dsn).get("dbname") or "postgres"
            if dbname is None and target in {
                f"human_{environment.value}" for environment in Environment
            }:
                raise ConfigError("管理员 DSN 请指向维护库，例如 postgres。")
            conn = await AsyncConnection.connect(
                admin_dsn,
                dbname=target,
                connect_timeout=_CONNECT_TIMEOUT,
                autocommit=True,
            )
        else:
            if password is None or not password.get_secret_value():
                raise ConfigError(
                    "缺少管理员凭证，请设置 POSTGRES_PASSWORD 或 HUMAN_PG_ADMIN_DSN。"
                )
            conn = await AsyncConnection.connect(
                host=database.host,
                port=database.port,
                dbname=dbname or "postgres",
                user="postgres",
                password=password.get_secret_value(),
                connect_timeout=_CONNECT_TIMEOUT,
                autocommit=True,
            )
    except Error as error:
        raise _connection_error(error) from None
    except ValueError:
        raise DatabaseUnavailable() from None
    async with conn:
        yield conn
