import asyncio
from datetime import timedelta

import pytest
from psycopg_pool import AsyncConnectionPool

from human.config import Config
from human.core.clock import SimClock
from human.store.db import connect


@pytest.mark.asyncio
async def test_pool_io_keeps_simulation_busy_but_idle_workers_do_not(
    sandbox_database: Config,
) -> None:
    database = sandbox_database.database
    start = sandbox_database.clock.start
    assert start is not None
    clock = SimClock(start)
    await clock.advance(timedelta(0))
    deadlines = [start + timedelta(minutes=30 * index) for index in range(1, 7)]
    async with connect(sandbox_database) as conn:
        await conn.execute(
            "CREATE TABLE public.test_clock_ticks (position integer PRIMARY KEY, time timestamptz)"
        )

    async with AsyncConnectionPool(
        kwargs={
            "host": database.host,
            "port": database.port,
            "dbname": database.name,
            "user": database.user,
            "password": sandbox_database.require_database_password().get_secret_value(),
        },
        min_size=1,
        max_size=1,
        timeout=3,
        open=False,
    ) as pool:
        await pool.wait(timeout=3)
        commits = []

        async def record() -> None:
            for position, deadline in enumerate(deadlines, start=1):
                await clock.sleep_until(deadline)
                with clock.no_park("数据库事务"):
                    async with pool.connection() as conn:
                        await conn.execute("SET LOCAL statement_timeout = '2s'")
                        await conn.execute("SELECT pg_sleep(0.01)")
                        await conn.execute(
                            "INSERT INTO public.test_clock_ticks VALUES (%s, %s)",
                            (position, clock.now()),
                        )
                    commits.append(clock.now())

        task = clock.spawn(record(), name="每半小时查询并提交")
        async with asyncio.timeout(8):
            try:
                await clock.advance_to(deadlines[-1], idle_timeout=3)
                assert task.done()
                task.result()
                assert commits == deadlines
                assert pool.get_stats()["pool_available"] == 1
                # Pool stays open, with its own background workers and no participants.
                await clock.advance(timedelta(days=8), idle_timeout=0.2)
                assert clock.now() == deadlines[-1] + timedelta(days=8)
            finally:
                await clock.close()

    async with connect(sandbox_database) as conn:
        rows = await (
            await conn.execute("SELECT time FROM public.test_clock_ticks ORDER BY position")
        ).fetchall()
    assert rows == [(deadline,) for deadline in deadlines]
