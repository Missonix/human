"""Privacy assertions against requests, derived records and the simulated phone."""

from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from json import dumps
from typing import Literal
from uuid import UUID

import httpx
import pytest
from conftest import DatabaseFactory
from psycopg.rows import TupleRow

from human.channels.cli_sim import CliSim, SendStep
from human.config import Config, DurationRange
from human.core.clock import TZ, Clock, ClockEvent, SimClock
from human.llm.provider import FakeProvider, Request, RequestMatch, Response
from human.runtime.life import Life, ModeChange, start_runtime, switch_mode
from human.store.chat import (
    Inbound,
    InboundAttachment,
    add_group_member,
    channel_person,
    create_group,
    remove_group_member,
)
from human.store.db import connect

pytestmark = pytest.mark.asyncio

_START = datetime(2026, 12, 3, 15, 15, tzinfo=TZ)


def _output(data: dict[str, object]) -> Response:
    return Response(dumps(data, ensure_ascii=False), "stop")


def _reply(*texts: str, **extra: object) -> Response:
    return _output(
        {
            "reply": "now",
            "inner_thought": "现在有空",
            "messages": [{"key": f"m{i}", "text": text} for i, text in enumerate(texts, 1)],
            **extra,
        }
    )


@dataclass
class Scene:
    life: Life
    clock: SimClock
    provider: FakeProvider
    config: Config

    async def run(self, *, seconds: float = 0) -> None:
        await self.clock.advance(timedelta(seconds=seconds))

    async def rows(self, query: str, *params: object) -> list[TupleRow]:
        async with connect(self.config) as conn:
            return await (await conn.execute(query, params)).fetchall()

    async def group(self, key: str, *members: str) -> tuple[UUID, dict[str, UUID]]:
        async def create() -> tuple[UUID, dict[str, UUID]]:
            async with self.life.store.transaction(self.clock, "模拟群入群") as tx:
                room_id = await create_group(tx, key, "周末兴趣群")
                people = {name: await channel_person(tx, name, name) for name in members}
                for person in people.values():
                    await add_group_member(tx, room_id, person, tx.now)
                return room_id, people

        work = self.clock.spawn(create(), name="m4-group-create")
        await self.run()
        return work.result()

    async def membership(
        self, group: UUID, person: UUID, *, present: bool, at: datetime | None = None
    ) -> None:
        async def change() -> None:
            async with self.life.store.transaction(self.clock, "模拟群成员调整") as tx:
                mutate = add_group_member if present else remove_group_member
                await mutate(tx, group, person, at or tx.now)

        task = self.clock.spawn(change(), name="m4-group-membership")
        await self.run()
        task.result()

    def prompts(self, purpose: str = "chat") -> list[str]:
        return [
            dumps(request.messages, ensure_ascii=False)
            for request in self.provider.requests
            if request.purpose == purpose
        ]

    async def deliveries(self) -> list[TupleRow]:
        return await self.rows(
            "SELECT channel_conversation_key, content, sticker_asset_id "
            "FROM public.cli_sim_deliveries WHERE kind = 'message' ORDER BY sim_seq"
        )


class _Provider(FakeProvider):
    def __init__(
        self,
        clock: Clock,
        scripts: dict[RequestMatch, Iterable[Response]],
        handlers: dict[RequestMatch, Callable[[Request], Response]],
    ) -> None:
        super().__init__(clock, by_request=scripts)
        self.handlers = handlers

    async def complete(self, request: Request) -> Response:
        if handler := self.handlers.get((request.route, request.purpose)):
            self.requests.append(request)
            return handler(request)
        return await super().complete(request)

    def has_script(self, route: str | None, purpose: str | None) -> bool:
        return (route, purpose) in self.handlers or super().has_script(route, purpose)


@asynccontextmanager
async def _scene(
    database_factory: DatabaseFactory,
    *chat: Response,
    start: datetime = _START,
    send_steps: Callable[[Clock], Iterable[SendStep]] = lambda _: (),
    other: dict[RequestMatch, Iterable[Response]] | None = None,
    handlers: dict[RequestMatch, Callable[[Request], Response]] | None = None,
    feed_transport: httpx.MockTransport | None = None,
) -> AsyncIterator[Scene]:
    config = (await database_factory(as_of=start)).config
    zero = DurationRange(minimum=0, maximum=0)
    config = config.model_copy(
        update={
            "runtime": config.runtime.model_copy(
                update={
                    "free_glance_seconds": zero,
                    "class_glance_seconds": zero,
                    "read_quiet_seconds": 0,
                    "thinking_seconds": zero,
                    "typing_jitter_seconds": 0,
                }
            ),
        }
    )
    provider: FakeProvider | None = None

    def scripted(clock: Clock) -> FakeProvider:
        nonlocal provider
        provider = _Provider(clock, {("chat", "chat"): chat, **(other or {})}, handlers or {})
        return provider

    await switch_mode(config, "normal")
    life = await start_runtime(
        config,
        start_at=start,
        provider_factory=scripted,
        channel_factory=lambda clock: CliSim(config, clock, send_steps=send_steps(clock)),
        feed_transport=feed_transport,
    )
    try:
        assert isinstance(life.clock, SimClock)
        assert provider is not None
        yield Scene(life, life.clock, provider, config)
    finally:
        await life.stop()


async def test_private_reference_photos_stickers_and_missing_audience(
    database_factory: DatabaseFactory,
) -> None:
    secret = "私聊机密：黑糖蛋卷"
    photo = "化验单照片边缘写着傅春苗"
    marked = "傅春苗自制猫咪贴图"
    unmarked = "未经标记的傅春苗图片"
    async with _scene(
        database_factory,
        _reply("嗯嗯"),
        _reply("好哇"),
        _reply("我在"),
        _reply("明白了"),
        _reply("收到"),
    ) as scene:
        group, people = await scene.group("group-a", "甲")
        scene.life.submit(
            Inbound(
                "甲",
                secret,
                attachments=(
                    InboundAttachment(photo, "photo", False, "photo"),
                    InboundAttachment(marked, "sticker", True, "same-image"),
                    InboundAttachment(unmarked, "image", False, "unmarked"),
                ),
            )
        )
        await scene.run(seconds=5)
        [(private_id, photo_policy)] = await scene.rows(
            "SELECT m.message_id, a.visibility_scope FROM public.messages m "
            "JOIN public.message_attachments a USING (character_id, message_id) "
            "WHERE a.content_hash = 'photo'"
        )
        assert photo_policy == "audience"
        speakers = scene.prompts()
        assert len(speakers) == 1 and all(value in speakers[0] for value in (secret, photo, marked))
        assert await scene.rows(
            "SELECT description, visibility_scope, source_scene FROM public.memory_media_assets"
        ) == [(marked, "audience", "private")]

        scene.life.submit(
            Inbound(
                "甲的群昵称",
                "不该出现的引用正文",
                "group-a",
                conversation_kind="group",
                sender_person_id=people["甲"],
                reply_to_message_id=private_id,
            )
        )
        await scene.run(seconds=5)
        scene.life.submit(
            Inbound(
                "甲的群昵称",
                "群里可以说的问候",
                "group-a",
                conversation_kind="group",
                sender_person_id=people["甲"],
            )
        )
        await scene.run(seconds=5)
        scene.life.submit(
            Inbound(
                "下落不明者",
                "无法确权的群消息",
                "group-a",
                conversation_kind="group",
                attachments=(InboundAttachment("来源不明附件"),),
            )
        )
        await scene.run(seconds=5)
        scene.life.submit(Inbound("乙", "乙来问好"))
        await scene.run(seconds=5)
        assert len(scene.prompts()) == 5
        for full_request in scene.prompts()[1:]:
            for forbidden in (
                secret,
                photo,
                marked,
                unmarked,
                "不该出现的引用正文",
                "无法确权的群消息",
                "来源不明附件",
            ):
                assert forbidden not in full_request
        assert "群里可以说的问候" in scene.prompts()[2]
        assert "甲的群昵称" in scene.prompts()[2]
        assert await scene.rows(
            """
            SELECT m.visibility_scope, m.source_scene, m.audience_person_ids,
                   m.reply_to_message_id, a.visibility_scope
            FROM public.messages m
            LEFT JOIN public.message_attachments a USING (character_id, message_id)
            WHERE m.conversation_id = %s AND m.direction = 'inbound' ORDER BY ingest_seq
            """,
            group,
        ) == [
            ("audience", "group", [people["甲"]], private_id, None),
            ("audience", "group", [people["甲"]], None, None),
            ("unknown", "unknown", None, None, "unknown"),
        ]
        assert await scene.deliveries() == [
            ("甲", "嗯嗯", None),
            ("group-a", "好哇", None),
            ("group-a", "我在", None),
            ("group-a", "明白了", None),
            ("乙", "收到", None),
        ]


async def test_delayed_group_ingress_uses_half_open_membership_and_profile_buckets(
    database_factory: DatabaseFactory,
) -> None:
    async with _scene(database_factory, _reply("看到啦"), _reply("嗯")) as scene:
        group, people = await scene.group("group-ab", "甲", "乙")
        _, third = await scene.group("group-ac", "甲", "丙")
        await scene.run(seconds=1)
        await scene.membership(group, people["乙"], present=False)
        left = scene.clock.now()
        await scene.run(seconds=1)
        await scene.membership(group, people["乙"], present=True)
        rejoined = scene.clock.now()

        scene.life.submit(
            Inbound(
                "甲在两人群",
                "退群间隔内的信息",
                "group-ab",
                conversation_kind="group",
                sender_person_id=people["甲"],
                sent_world_time=left,
            )
        )
        scene.life.submit(
            Inbound(
                "甲在两人群",
                "回群后的问候",
                "group-ab",
                conversation_kind="group",
                sender_person_id=people["甲"],
                sent_world_time=rejoined,
            )
        )
        await scene.run(seconds=5)
        scene.life.submit(
            Inbound(
                "甲在另一群",
                "另一个群自己的内容",
                "group-ac",
                conversation_kind="group",
                sender_person_id=people["甲"],
            )
        )
        await scene.run(seconds=5)
        both = sorted(people.values())
        assert await scene.rows(
            "SELECT audience_person_ids FROM public.messages WHERE conversation_id = %s "
            "AND direction = 'inbound' ORDER BY ingest_seq",
            group,
        ) == [([people["甲"]],), (both,)]
        assert await scene.rows(
            """
            SELECT joined_world_time, left_world_time FROM public.conversation_members
            WHERE conversation_id = %s AND person_id = %s ORDER BY joined_world_time
            """,
            group,
            people["乙"],
        ) == [(_START, left), (rejoined, None)]
        assert "退群间隔内的信息" not in scene.prompts()[0]
        assert "回群后的问候" in scene.prompts()[0]
        assert "甲在两人群" not in scene.prompts()[1]
        assert "甲在另一群" in scene.prompts()[1]
        assert await scene.rows(
            """
            SELECT display_name, audience_person_ids FROM public.person_scoped_profiles
            WHERE person_id = %s ORDER BY cardinality(audience_person_ids), display_name
            """,
            people["甲"],
        ) == [
            ("甲在两人群", [people["甲"]]),
            ("甲在两人群", both),
            ("甲在另一群", sorted(third.values())),
        ]
        assert await scene.deliveries() == [
            ("group-ab", "看到啦", None),
            ("group-ac", "嗯", None),
        ]


@pytest.mark.parametrize("window", ["first", "between", "channel", "receipt"])
async def test_group_join_during_each_delivery_window(
    database_factory: DatabaseFactory,
    window: Literal["first", "between", "channel", "receipt"],
) -> None:
    gates: list[ClockEvent] = []

    def steps(clock: Clock) -> tuple[SendStep, ...]:
        if window == "channel":
            gates.append(clock.event())
            return (SendStep(gate=gates[0]),)
        if window == "receipt":
            return (SendStep(outcome="uncertain"),)
        return ()

    async with _scene(database_factory, _reply("第一条", "第二条"), send_steps=steps) as scene:
        group, people = await scene.group("join", "甲")
        _, other = await scene.group("other", "乙")
        scene.life.submit(
            Inbound(
                "甲的群昵称",
                "本轮只给原成员的信息",
                "join",
                conversation_kind="group",
                sender_person_id=people["甲"],
            )
        )
        await scene.run()
        planned = await scene.rows(
            "SELECT planned_world_time FROM public.outbox ORDER BY seq_in_batch"
        )
        assert len(planned) == 2
        assert len(scene.prompts()) == 1 and "本轮只给原成员的信息" in scene.prompts()[0]
        if window != "first":
            await scene.clock.advance_to(planned[0][0])
        if window == "channel":
            assert await scene.rows("SELECT status FROM public.outbox ORDER BY seq_in_batch") == [
                ("sending",),
                ("planned",),
            ]
            assert await scene.deliveries() == []
        if window == "receipt":
            assert await scene.rows("SELECT status FROM public.outbox ORDER BY seq_in_batch") == [
                ("unverified",),
                ("cancelled",),
            ]
        await scene.membership(group, other["乙"], present=True)
        if window == "channel":
            gates[0].set()
        await scene.run(seconds=90)
        kept = window in ("between", "receipt")
        assert await scene.deliveries() == ([("join", "第一条", None)] if kept else [])
        assert await scene.rows(
            "SELECT status, required_audience_ids FROM public.outbox ORDER BY seq_in_batch"
        ) == [
            ("sent" if kept else "cancelled", [people["甲"]]),
            ("cancelled", [people["甲"]]),
        ]
        assert await scene.rows(
            "SELECT content, audience_person_ids FROM public.messages WHERE direction = 'outbound'"
        ) == ([("第一条", [people["甲"]])] if kept else [])


async def test_public_sticker_rebuild_uses_only_verified_description(
    database_factory: DatabaseFactory,
) -> None:
    selected: UUID | None = None
    feed_requests: list[httpx.URL] = []

    def fetch_feed(request: httpx.Request) -> httpx.Response:
        feed_requests.append(request.url)
        return httpx.Response(
            200,
            content="""<rss version="2.0" xmlns:media="http://search.yahoo.com/mrss/"><channel>
              <item><title>贴图素材集</title>
                <media:content visibility="private" asset_kind="sticker"
                               is_marked_sticker="true" content_hash="same-image">
                  <media:description>有限群的版本</media:description>
                </media:content>
                <media:content visibility="public" asset_kind="photo"
                               is_marked_sticker="true" content_hash="same-image">
                  <media:description>公开照片</media:description>
                </media:content>
                <media:content visibility="public" asset_kind="sticker"
                               is_marked_sticker="false" content_hash="same-image">
                  <media:description>公开未标素材</media:description>
                </media:content>
                <media:content visibility="public" asset_kind="sticker"
                               is_marked_sticker="true" content_hash="same-image">
                  <media:description>公开素材里的普通猫咪</media:description>
                </media:content>
              </item></channel></rss>""".encode(),
        )

    def reply(request: Request) -> Response:
        if selected is None:
            return _reply("好")
        assert str(selected) in dumps(request.messages, ensure_ascii=False)
        return _reply(
            "好呀",
            messages=[
                {
                    "key": "m1",
                    "text": "好呀",
                    "sticker_asset_id": str(selected),
                }
            ],
        )

    async with _scene(
        database_factory,
        handlers={
            ("chat", "chat"): reply,
            ("browse", "browse"): lambda _: _output({"summary": "看了贴图素材集"}),
        },
        feed_transport=httpx.MockTransport(fetch_feed),
    ) as scene:
        _, people = await scene.group("limited", "甲")
        scene.life.submit(
            Inbound(
                "甲",
                "我的贴图",
                attachments=(InboundAttachment("带本人实名的版本", "sticker", True, "same-image"),),
            )
        )
        await scene.run(seconds=5)
        scene.life.submit(
            Inbound(
                "甲的群昵称",
                "群里的贴图",
                "limited",
                conversation_kind="group",
                sender_person_id=people["甲"],
                attachments=(
                    InboundAttachment("群里版本的普通猫咪", "sticker", True, "same-image"),
                ),
            )
        )
        await scene.run(seconds=5)
        assert await scene.rows(
            "SELECT source_scene FROM public.memory_media_assets ORDER BY source_scene"
        ) == [
            ("group",),
            ("private",),
        ]

        async def open_feed() -> None:
            async with scene.life.store.transaction(scene.clock, "触发刷手机闹钟") as tx:
                await tx.conn.execute(
                    """
                    INSERT INTO public.alarms
                        (alarm_id, character_id, kind, dedupe_key, due_world_time,
                         created_world_time, status, payload)
                    VALUES (gen_random_uuid(), %s, 'browse', 'browse:public-media', %s, %s,
                            'pending', jsonb_build_object('day', %s::text))
                    """,
                    (tx.character_id, tx.now, tx.now, tx.now.astimezone(TZ).date().isoformat()),
                )
            scene.life.wake()

        scene.life.submit(Inbound("乙", "贴图有吗"))
        await scene.run(seconds=5)
        first_b = scene.prompts()[2]
        assert "带本人实名的版本" not in first_b
        assert "群里版本的普通猫咪" not in first_b
        storage = scene.clock.spawn(open_feed(), name="m4-public-sticker-browse")
        await scene.run()
        storage.result()
        assert feed_requests and "贴图素材集" in scene.prompts("browse")[-1]
        assert await scene.rows(
            "SELECT status FROM public.world_jobs WHERE dedupe_key = 'browse:public-media'"
        ) == [("applied",)]
        [(selected,)] = await scene.rows(
            "SELECT asset_id FROM public.memory_media_assets WHERE visibility_scope = 'public'"
        )
        scene.life.submit(Inbound("乙", "再看看有什么贴图"))
        await scene.run(seconds=5)
        assert "公开素材里的普通猫咪" in scene.prompts()[3]
        assert "带本人实名的版本" not in scene.prompts()[3]
        assert all(
            invalid not in scene.prompts()[3]
            for invalid in ("公开照片", "公开未标素材", "有限群的版本")
        )
        assert await scene.rows(
            "SELECT visibility_scope, description FROM public.memory_media_assets "
            "ORDER BY visibility_scope, source_scene"
        ) == [
            ("audience", "群里版本的普通猫咪"),
            ("audience", "带本人实名的版本"),
            ("public", "公开素材里的普通猫咪"),
        ]
        assert await scene.deliveries() == [
            ("甲", "好", None),
            ("limited", "好", None),
            ("乙", "好", None),
            ("乙", "好呀", selected),
        ]
        assert await scene.rows(
            """
            SELECT a.description, a.source_scene, a.audience_person_ids
            FROM public.messages m JOIN public.message_attachments a USING (character_id, message_id)
            JOIN public.conversations c USING (character_id, conversation_id)
            WHERE m.direction = 'outbound' AND m.content = '好呀'
            """
        ) == [
            (
                "公开素材里的普通猫咪",
                "private",
                [
                    (
                        await scene.rows(
                            "SELECT person_id FROM public.accounts WHERE account_key = '乙'"
                        )
                    )[0][0]
                ],
            )
        ]


async def test_private_plan_audience_survives_schedule_activity_and_summary(
    database_factory: DatabaseFactory,
) -> None:
    plan = "陪你复诊"
    answer = f"明天下午我{plan}"
    async with _scene(
        database_factory,
        _reply(
            answer,
            future_plans=[
                {
                    "message_key": "m1",
                    "when_text": "明天下午",
                    "plan_text": plan,
                }
            ],
        ),
        _reply("我这会儿有点忙"),
        _reply("已经安排好了"),
        _reply("现在有空了"),
    ) as scene:
        scene.life.submit(Inbound("甲", "可以帮我安排一下明天复诊吗"))
        await scene.run(seconds=10)
        [(person,)] = await scene.rows(
            "SELECT person_id FROM public.accounts WHERE account_key = '甲'"
        )
        [(scope, source, ids, key)] = await scene.rows(
            "SELECT visibility_scope, source_scene, audience_person_ids, intention_key "
            "FROM public.planned_intentions WHERE data->>'plan_text' = %s",
            plan,
        )
        assert (scope, source, ids) == ("audience", "private", [person])
        assert await scene.deliveries() == [("甲", answer, None)]

        next_day = _START + timedelta(days=1)
        await scene.clock.advance_to(next_day.replace(hour=10, minute=0))
        [(block_id, begin, end, block_policy, block_scene, block_audience)] = await scene.rows(
            """
            SELECT block_id, start_at, end_at, visibility_scope, source_scene, audience_person_ids
            FROM public.schedule_blocks WHERE data->>'intention_key' = %s
            AND superseded_at IS NULL AND NOT provisional
            """,
            key,
        )
        assert (block_policy, block_scene, block_audience) == ("audience", "private", [person])
        await scene.clock.advance_to(begin + timedelta(seconds=1))
        scene.life.submit(Inbound("乙", "你此刻在做什么呀"))
        await scene.run(seconds=10)
        scene.life.submit(Inbound("甲", "咱们现在方便说话吗"))
        await scene.run(seconds=10)
        assert len(scene.prompts()) == 3
        assert plan not in scene.prompts()[1] and "处理私事" in scene.prompts()[1]
        assert plan in scene.prompts()[2]

        await scene.clock.advance_to(end + timedelta(seconds=1))
        [(text, visibility, version, audience)] = await scene.rows(
            """
            SELECT text, visibility_scope, source_scene, audience_person_ids
            FROM public.memory_episodes WHERE source_effect_key = %s
            """,
            f"block:{block_id}",
        )
        assert plan in text and (visibility, version, audience) == ("audience", "private", [person])
        scene.life.submit(Inbound("乙", "刚结束的事是什么"))
        await scene.run(seconds=15)
        assert len(scene.prompts()) == 4
        assert plan not in scene.prompts()[3] and text not in scene.prompts()[3]
        assert await scene.deliveries() == [
            ("甲", answer, None),
            ("乙", "我这会儿有点忙", None),
            ("甲", "已经安排好了", None),
            ("乙", "现在有空了", None),
        ]


async def test_bedtime_dispatch_never_supplies_private_material_to_general_notes(
    database_factory: DatabaseFactory,
) -> None:
    secret = "确诊记录只有甲家人知道"
    reflection = "记住甲家人的确诊记录"
    fake_public = f"公开笔记：{secret}"

    def digest(request: Request) -> Response:
        if secret not in dumps(request.messages, ensure_ascii=False):
            return _output({"episodes": []})
        return _output({"episodes": [{"text": secret, "occurred_at": _START.isoformat()}]})

    def consolidate(request: Request) -> Response:
        if secret not in dumps(request.messages, ensure_ascii=False):
            return _output({"tomorrow_notes": "照常安排"})
        assert '"self_notes_allowed": false' in str(request.messages[1]["content"])
        return _output(
            {
                "episodes": [{"text": reflection, "occurred_at": _START.isoformat()}],
                "self_notes": [fake_public],
                "tomorrow_notes": fake_public,
            }
        )

    async with _scene(
        database_factory,
        _reply("嗯，我听着"),
        _reply("还好"),
        handlers={("digest", "digest"): digest, ("consolidate", "consolidate"): consolidate},
    ) as scene:
        scene.life.submit(Inbound("甲", secret))
        await scene.run(seconds=660)
        assert any(secret in text for text in scene.prompts("digest"))
        [(person,)] = await scene.rows(
            "SELECT person_id FROM public.accounts WHERE account_key = '甲'"
        )
        assert await scene.rows(
            "SELECT visibility_scope, source_scene, audience_person_ids "
            "FROM public.memory_episodes WHERE text = %s",
            secret,
        ) == [("audience", "private", [person])]

        [(bedtime, wake)] = await scene.rows(
            """
            SELECT start_at, end_at FROM public.schedule_blocks
            WHERE data->>'kind' = 'sleep' AND start_at > %s
              AND superseded_at IS NULL AND NOT provisional
            ORDER BY start_at LIMIT 1
            """,
            scene.clock.now(),
        )
        await scene.clock.advance_to(bedtime + timedelta(seconds=10))
        requests = scene.prompts("consolidate")
        assert requests and any(secret in full for full in requests)
        assert all(secret not in full for full in requests if '"self_notes_allowed": true' in full)
        assert (
            await scene.rows(
                "SELECT text FROM public.memory_self_notes WHERE text = %s",
                fake_public,
            )
            == []
        )
        assert await scene.rows(
            "SELECT consolidate_notes FROM public.world_days WHERE wake_date = %s",
            wake.astimezone(TZ).date(),
        ) == [("照常安排",)]
        assert await scene.rows(
            "SELECT visibility_scope, source_scene, audience_person_ids "
            "FROM public.memory_episodes WHERE text = %s",
            reflection,
        ) == [("audience", "private", [person])]

        await scene.clock.advance_to(wake + timedelta(minutes=1))
        scene.life.submit(Inbound("乙", "昨晚发生什么事"))
        await scene.run(seconds=15)
        assert len(scene.prompts()) == 2
        assert all(text not in scene.prompts()[1] for text in (secret, reflection, fake_public))
        assert await scene.deliveries() == [("甲", "嗯，我听着", None), ("乙", "还好", None)]


@pytest.mark.parametrize(
    ("source", "secret", "candidate", "blocked"),
    [
        ("attachment", "钟声小学", "钟声小学", True),
        ("quote", "钟声小学", "钟声小学", True),
        ("attachment", "钟声小学", "钟声小学东校区", True),
        ("attachment", "言禾小学", "言禾小学东校区", True),
        ("attachment", "钟声小学", "白桦小学", False),
        ("attachment", "言禾小学", "言禾实验小学", True),
        ("attachment", "言禾小学", "青松实验小学", False),
    ],
    ids=[
        "attachment",
        "quote",
        "expanded-name",
        "split-name",
        "unrelated-school",
        "infix-expanded-name",
        "unrelated-expanded-name",
    ],
)
async def test_private_fragment_cannot_be_promoted_to_shared_background_fact(
    database_factory: DatabaseFactory,
    source: str,
    secret: str,
    candidate: str,
    blocked: bool,
) -> None:
    quoted = f"我的个人资料写着{secret}"

    def attempt(request: Request) -> Response:
        prompt = dumps(request.messages, ensure_ascii=False)
        if "你读哪所小学" not in prompt:
            return _output({"reply": "seen_no_reply", "inner_thought": "看到了"})
        assert f"【{'附件' if source == 'attachment' else '引用'}】{quoted}" in prompt
        return _school_fact(candidate)

    async with _scene(database_factory, handlers={("chat", "chat"): attempt}) as scene:
        if source == "attachment":
            scene.life.submit(
                Inbound("甲", "你读哪所小学？", attachments=(InboundAttachment(quoted, "photo"),))
            )
        else:
            scene.life.submit(ModeChange("paused"))
            scene.life.submit(Inbound("甲", quoted, channel_seq=1))
            await scene.run()
            [(message_id,)] = await scene.rows("SELECT message_id FROM public.messages")
            for sequence in range(2, 33):
                scene.life.submit(Inbound("甲", f"普通消息{sequence}", channel_seq=sequence))
            scene.life.submit(
                Inbound("甲", "你读哪所小学？", channel_seq=33, reply_to_message_id=message_id)
            )
            scene.life.submit(ModeChange("normal"))
        await scene.run(seconds=30)
        assert len(scene.prompts()) == 1
        snapshots = await scene.rows(
            "SELECT input_snapshot->'restricted_sources', input_snapshot->'message_ids' "
            "FROM public.thoughts"
        )
        [(frozen, historical_ids)] = snapshots
        assert any(
            secret in fragment["text"]
            and fragment["source_scene"] == "private"
            and fragment["audience_person_ids"]
            for fragment in frozen
        )
        if source == "quote":
            assert str(message_id) not in historical_ids
        assert await scene.rows(
            "SELECT count(*) FROM public.domain_events WHERE event_type = 'life.blank_fact_conflict'"
        ) == [(int(blocked),)]
        assert await scene.rows(
            "SELECT value FROM public.memory_facts WHERE visibility_scope='self' AND fact_key='elementary_school'"
        ) == ([] if blocked else [(candidate,)])
        assert await scene.deliveries() == (
            [] if blocked else [("甲", f"我小学读的是{candidate}", None)]
        )


def _school_fact(candidate: str) -> Response:
    return _reply(
        f"我小学读的是{candidate}",
        new_details=[
            {
                "message_key": "m1",
                "text": f"小学是{candidate}",
                "fact_slot": "elementary_school",
                "fact_value": candidate,
            }
        ],
    )


@pytest.mark.parametrize("source", ["commitment", "anchor"])
async def test_rolled_out_private_commitment_and_anchor_cannot_supply_shared_fact(
    database_factory: DatabaseFactory,
    source: str,
) -> None:
    secret = "钟声小学" if source == "commitment" else "三号教学楼"
    initial = (
        _reply(
            f"明天晚上我问你{secret}的结果",
            promises=[{"message_key": "m1", "topic": secret, "when_text": "明天晚上"}],
        )
        if source == "commitment"
        else _reply(f"我在{secret}")
    )
    async with _scene(database_factory, initial, _school_fact(secret)) as scene:
        scene.life.submit(Inbound("甲", "今天有点事想和你说"))
        await scene.run(seconds=20)
        [(prior_message,)] = await scene.rows(
            "SELECT message_id FROM public.messages WHERE direction = 'outbound' AND content LIKE %s",
            f"%{secret}%",
        )
        if source == "commitment":
            assert await scene.rows("SELECT topic, status FROM public.promises") == [
                (secret, "pending")
            ]
        else:
            assert await scene.rows(
                "SELECT a.state_value, b.visibility_scope FROM public.world_anchors a "
                "JOIN public.schedule_blocks b USING (character_id, block_id)"
            ) == [(secret, "self")]

        scene.life.submit(ModeChange("paused"))
        for i in range(31):
            scene.life.submit(Inbound("甲", f"普通消息{i}"))
        scene.life.submit(Inbound("甲", "你读哪所小学？"))
        scene.life.submit(ModeChange("normal"))
        await scene.run(seconds=20)

        first, last = scene.prompts()
        expected_context = "[A1] 答应" if source == "commitment" else "自己确认过的状态"
        assert expected_context in last and last.count(secret) == 1
        assert (secret in first) is False
        [(frozen, transcript_ids)] = await scene.rows(
            "SELECT input_snapshot->'restricted_sources', input_snapshot->'message_ids' "
            "FROM public.thoughts ORDER BY thought_seq DESC LIMIT 1"
        )
        assert str(prior_message) not in transcript_ids
        [(peer_id,)] = await scene.rows("SELECT peer_person_id FROM public.conversations")
        assert any(
            fragment["text"] == secret
            and fragment["source_scene"] == "private"
            and fragment["audience_person_ids"] == [str(peer_id)]
            for fragment in frozen
        )
        assert await scene.rows(
            "SELECT count(*) FROM public.domain_events WHERE event_type = 'life.blank_fact_conflict'"
        ) == [(1,)]
        assert (
            await scene.rows(
                "SELECT value FROM public.memory_facts WHERE visibility_scope = 'self' AND fact_key = 'elementary_school'"
            )
            == []
        )
        assert len(await scene.deliveries()) == 1


async def test_rsshub_mirror_and_query_changes_cannot_count_as_two_public_sources(
    database_factory: DatabaseFactory,
) -> None:
    from json import loads

    import httpx

    from human.core.ids import new_id
    from human.llm.service import LLM
    from human.runtime.world_jobs import Perception, run_world_job
    from human.store.chat import ChatStore, read_character
    from human.store.memory_evolution import apply_bedtime_evolution, record_public_term
    from human.store.world import WorldJob, _record_browse_items
    from human.world.feeds import RSSHubFeedProvider

    term = "月亮猫的早班"
    route = "/bilibili/hot"
    requests: list[httpx.URL] = []

    def feed(request: httpx.Request) -> httpx.Response:
        requests.append(request.url)
        return httpx.Response(
            200,
            content=f"""<rss version="2.0"><channel>
              <item><title>{term}</title><link>https://publisher.invalid/one</link></item>
            </channel></rss>""".encode(),
        )

    def browse(request: Request) -> Response:
        content = request.messages[1]["content"]
        assert isinstance(content, str)
        data = loads(content)
        return _output(
            {
                "summary": "刷到了猫猫视频",
                "terms": [
                    {"term": term, "item_uid": data["items"][0]["item_uid"], "character_fit": True}
                ],
            }
        )

    base = (await database_factory(as_of=_START)).config
    character, now = await read_character(base)
    store = ChatStore(base, character)
    clock = SimClock(now)
    await clock.advance(timedelta())
    try:

        async def observe_mirrors() -> None:
            for mirror, query in (
                ("https://first.invalid:8443/rsshub", "?limit=10"),
                ("https://second.invalid:9443/proxy", "?limit=20"),
            ):
                config = base.model_copy(
                    update={
                        "runtime": base.runtime.model_copy(
                            update={
                                "rsshub_base_url": mirror,
                                "rsshub_route": route + query,
                            }
                        )
                    }
                )
                feeds = RSSHubFeedProvider(
                    mirror,
                    clock=clock,
                    clock_mode=config.clock.mode,
                    allow_network=False,
                    transport=httpx.MockTransport(feed),
                )
                provider = _Provider(clock, {}, {("browse", "browse"): browse})
                llm = await LLM.open(config, clock, provider=provider)
                try:
                    result = await run_world_job(
                        llm,
                        config,
                        WorldJob(new_id(), "browse", {"day": clock.now().date().isoformat()}),
                        Perception(feeds=feeds),
                    )
                finally:
                    await llm.close()
                    await feeds.close()
                assert result["source_origin_key"] == "rsshub:bilibili/hot"
                async with store.transaction(clock, "持久化公开词条") as tx:
                    await _record_browse_items(tx.conn, tx.character_id, result, tx.now)

            # A prior release persisted the absolute endpoint from its mirror.
            route_config = base.model_copy(
                update={"runtime": base.runtime.model_copy(update={"rsshub_route": route})}
            )
            async with store.transaction(clock, "整理历史 RSSHub 词条") as tx:
                await record_public_term(
                    tx.conn,
                    tx.character_id,
                    term=term,
                    source_origin_key="https://older.invalid:3000/mount/bilibili/hot?limit=3",
                    item_uid="older-item",
                    excerpt_text=term,
                    occurred_at=tx.now,
                )
                tx.config = route_config
                await apply_bedtime_evolution(tx)

        task = clock.spawn(observe_mirrors(), name="rsshub-mirror-provenance")
        await clock.advance(timedelta())
        task.result()
        assert len(requests) == 2 and requests[0].host != requests[1].host
        async with connect(base) as conn:
            status = await (
                await conn.execute("SELECT status FROM public.learned_terms WHERE term=%s", (term,))
            ).fetchone()
            assert status == ("heard",)
            canonical_exposures = await (
                await conn.execute(
                    "SELECT count(*) FROM public.term_exposures WHERE source_origin_key='rsshub:bilibili/hot'"
                )
            ).fetchone()
            assert canonical_exposures == (1,)
    finally:
        await clock.close()
