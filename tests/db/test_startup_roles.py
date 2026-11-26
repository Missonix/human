import pytest
from psycopg import sql

from human.core.errors import SuperuserNotAllowed
from human.startup import check
from human.store.db import connect, connect_admin


@pytest.mark.asyncio
async def test_startup_rejects_superuser_login_with_ordinary_default_role(database_factory) -> None:
    login = (await database_factory(initialize=False)).config
    ordinary = (await database_factory(initialize=False)).config
    login_role = sql.Identifier(login.database.user)
    ordinary_role = sql.Identifier(ordinary.database.user)
    database = sql.Identifier(login.database.name)
    async with connect_admin(login.database) as admin:
        await admin.execute(sql.SQL("ALTER ROLE {} SUPERUSER").format(login_role))
        try:
            await admin.execute(
                sql.SQL("ALTER ROLE {} IN DATABASE {} SET role TO {}").format(
                    login_role, database, ordinary_role
                )
            )
            async with connect(login) as conn:
                identities = await (
                    await conn.execute("SELECT session_user, current_user")
                ).fetchone()
            assert identities == (login.database.user, ordinary.database.user)
            with pytest.raises(SuperuserNotAllowed):
                async with check(login):
                    pass
        finally:
            await admin.execute(
                sql.SQL("ALTER ROLE {} IN DATABASE {} RESET role").format(login_role, database)
            )
            await admin.execute(sql.SQL("ALTER ROLE {} NOSUPERUSER").format(login_role))
