"""PostgreSQL connections. Callers use explicit transactions for grouped writes."""

from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from psycopg import AsyncConnection, Error, errors
from psycopg.rows import TupleRow
from pydantic import SecretStr

from human.config import Config, DatabaseConfig, admin_password
from human.core.errors import DatabaseUnavailable

MAINTENANCE_DATABASE = "postgres"
_CONNECT_TIMEOUT = 5


def _connection_error(error: Error) -> DatabaseUnavailable:
    # libpq can report login failures without a SQLSTATE. Use its message to
    # classify the error, but never include the raw diagnostic in our output.
    detail = str(error).casefold()
    if isinstance(error, errors.InsufficientPrivilege) or "connect privilege" in detail:
        return DatabaseUnavailable("这个账号不能连这个库，可能连错了环境。请检查库名和账号。")
    if "no pg_hba.conf entry" in detail or "pg_hba.conf rejects connection" in detail:
        return DatabaseUnavailable("数据库访问规则拒绝连接。请检查 pg_hba.conf 的访问规则。")
    if isinstance(error, (errors.InvalidPassword, errors.InvalidAuthorizationSpecification)) or any(
        hint in detail for hint in ("authentication failed", "no password supplied")
    ):
        return DatabaseUnavailable("数据库认证失败。请检查连接配置中的账号和密码。")
    if isinstance(error, errors.TooManyConnections) or any(
        hint in detail
        for hint in ("too many clients", "too many connections", "remaining connection slots")
    ):
        return DatabaseUnavailable("数据库连接数已满。请关闭闲置连接或稍后重试。")
    return DatabaseUnavailable()


@asynccontextmanager
async def _connect(
    database: DatabaseConfig, *, dbname: str, user: str, password: SecretStr
) -> AsyncIterator[AsyncConnection[TupleRow]]:
    try:
        conn = await AsyncConnection.connect(
            host=database.host,
            port=database.port,
            dbname=dbname,
            user=user,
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


def connect(
    config: Config, *, dbname: str | None = None
) -> AbstractAsyncContextManager[AsyncConnection[TupleRow]]:
    return _connect(
        config.database,
        dbname=config.database.name if dbname is None else dbname,
        user=config.database.user,
        password=config.require_database_password(),
    )


def connect_admin(
    database: DatabaseConfig, *, dbname: str = MAINTENANCE_DATABASE, read_dotenv: bool = True
) -> AbstractAsyncContextManager[AsyncConnection[TupleRow]]:
    return _connect(
        database, dbname=dbname, user="postgres", password=admin_password(read_dotenv=read_dotenv)
    )
