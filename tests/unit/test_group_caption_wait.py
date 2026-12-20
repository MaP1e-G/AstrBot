import asyncio
from types import SimpleNamespace

import pytest

from astrbot.api.message_components import Image, Plain
from astrbot.api.provider import ProviderRequest
from astrbot.builtin_stars.astrbot.group_chat_context import GroupChatContext
from astrbot.builtin_stars.astrbot.main import Main
from astrbot.core.config.default import DEFAULT_CONFIG
from astrbot.core.platform.astr_message_event import AstrMessageEvent
from astrbot.core.platform.astrbot_message import AstrBotMessage, MessageMember
from astrbot.core.platform.message_type import MessageType
from astrbot.core.platform.platform_metadata import PlatformMetadata

pytestmark = pytest.mark.asyncio


def message(*components, session="one"):
    msg = AstrBotMessage()
    msg.type = MessageType.GROUP_MESSAGE
    msg.self_id = "bot"
    msg.sender = MessageMember(user_id="sender", nickname="Alice")
    msg.message = list(components)
    return AstrMessageEvent("", msg, PlatformMetadata("test", "", "test"), session)


@pytest.fixture
def captions():
    settings = dict(DEFAULT_CONFIG["provider_ltm_settings"])
    settings.update(
        group_icl_enable=True, image_caption=True, image_caption_provider_id="test"
    )
    config = dict(DEFAULT_CONFIG, provider_ltm_settings=settings)
    main = Main.__new__(Main)
    main.context = SimpleNamespace(
        get_config=lambda **kw: config,
        conversation_manager=SimpleNamespace(on_current_conversation_deleted=None),
    )
    cache = main.group_chat_context = GroupChatContext(None, main.context)
    started = asyncio.Queue()
    gates = {}

    async def describe(name, *_):
        gates[name] = asyncio.get_running_loop().create_future()
        started.put_nowait(name)
        return await gates[name]

    cache.get_image_caption = describe

    async def receive(event):
        assert not [item async for item in main.on_message(event)]
        return event

    async def history(event=None):
        if event is None:
            event = await receive(message(Plain("question")))
        req = ProviderRequest()
        await main.decorate_llm_req(event, req)
        return "".join(part.text for part in req.extra_user_content_parts)

    async def start(name, *more):
        task = asyncio.create_task(receive(message(Image(file=name), *more)))
        assert await asyncio.wait_for(started.get(), 1) == name
        return task

    return SimpleNamespace(
        main=main,
        settings=settings,
        cache=cache,
        started=started,
        gates=gates,
        receive=receive,
        history=history,
        start=start,
    )


async def test_default_keeps_completion_order(captions):
    c = captions
    a = await c.start("A")
    assert not await c.history()
    c.gates["A"].set_result("photo A")
    await a
    assert "photo A" in await c.history()


async def test_caption_boundary_excludes_later_records_and_other_sessions(captions):
    c = captions
    c.settings["wait_for_image_caption"] = True
    a = await c.start("A")
    b = await c.receive(message(Plain("question")))
    later = await c.start("later")
    other = await c.receive(message(Plain("other"), session="two"))
    assert not await asyncio.wait_for(c.history(other), 1)
    waiting = asyncio.create_task(c.history(b))
    await asyncio.sleep(0)
    assert not waiting.done()
    await c.receive(message(Plain("newer text")))
    c.gates["A"].set_result("photo A")
    await a
    text = await asyncio.wait_for(waiting, 1)
    assert "photo A" in text and "newer text" not in text and not later.done()
    c.gates["later"].set_result("photo C")
    await later
    text = await c.history()
    assert "photo C" in text and "newer text" in text and "photo A" not in text


async def test_mixed_message_timeout_preserves_text_and_supplements_once(captions):
    c = captions
    c.settings.update(wait_for_image_caption=True, image_caption_wait_timeout=0)
    a = await c.start("A", Plain("original words"), Image(file="B"))
    c.gates["A"].set_result("first photo")
    assert await asyncio.wait_for(c.started.get(), 1) == "B"
    text = await c.history()
    assert "original words" in text and "first photo" in text and "[Image]" in text
    assert not c.gates["B"].cancelled()
    c.gates["B"].set_result("late photo")
    await a
    extra = await c.history()
    assert "Alice/" in extra and "late photo" in extra
    assert "original words" not in extra and "first photo" not in extra
    assert not await c.history()


@pytest.mark.parametrize(
    "action", ["platform", "unload", "evict", "cancel_caption", "cancel_request"]
)
async def test_interrupted_caption_wait(captions, action):
    c = captions
    c.settings["wait_for_image_caption"] = True
    if action == "evict":
        c.settings["group_message_max_cnt"] = 2
    a = await c.start("A")
    waiting = asyncio.create_task(c.history())
    await asyncio.sleep(0)
    assert not waiting.done()
    if action == "cancel_request":
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert not c.gates["A"].cancelled()
        c.gates["A"].set_result("preserved")
        await a
        assert "preserved" in await c.history()
        return
    if action == "cancel_caption":
        a.cancel()
        with pytest.raises(asyncio.CancelledError):
            await a
    elif action == "evict":
        await c.receive(message(Plain("newer")))
    elif action == "unload":
        await c.main.terminate()
    else:
        c.cache.clear_platform("test")
    assert not await asyncio.wait_for(waiting, 1)
    if not a.done():
        c.gates["A"].set_result("stale")
        await a
    assert "stale" not in await c.history()


async def test_one_timeout_for_two_captions_and_late_expiry(captions, monkeypatch):
    from astrbot.builtin_stars.astrbot import group_chat_context

    c = captions
    c.settings.update(wait_for_image_caption=True, image_caption_wait_timeout=1)
    a = await c.start("A", Plain("first message"))
    b = await c.start("B", Plain("second message"))
    # One second for the entire snapshot. Neither producer may be cancelled.
    task = asyncio.create_task(c.history())
    await asyncio.sleep(0)
    assert not task.done()
    text = await asyncio.wait_for(task, 1.8)
    assert "first message" in text and "second message" in text
    assert not a.done() and not b.done()
    c.gates["B"].set_result("second result")
    c.gates["A"].set_result("first result")
    await asyncio.gather(a, b)
    monkeypatch.setattr(
        group_chat_context, "time", SimpleNamespace(monotonic=lambda: float("inf"))
    )
    assert not await c.history()


async def test_timed_out_caption_no_longer_blocks_but_can_still_arrive(captions):
    c = captions
    c.settings.update(wait_for_image_caption=True, image_caption_wait_timeout=1)
    a = await c.start("A", Plain("original words"))
    assert "original words" in await c.history()
    # A stays pending through another turn, without spending another budget.
    assert not await asyncio.wait_for(c.history(), 0.5)
    b = await c.start("B")
    waiting = asyncio.create_task(c.history())
    await asyncio.sleep(0)
    assert not waiting.done()
    c.gates["B"].set_result("new photo")
    await b
    assert "new photo" in await asyncio.wait_for(waiting, 0.5)
    c.gates["A"].set_result("late photo")
    await a
    extra = await c.history()
    assert "late photo" in extra and "original words" not in extra
    assert not await c.history()


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        (True, 5),
        (False, 5),
        (None, 5),
        ("15", 15),
        (5.0, 5),
        (2.5, 2),
        (-1, 0),
        (5000, 60),
        (float("inf"), 5),
    ],
)
async def test_timeout_uses_bounded_integer_seconds(captions, value, seconds):
    captions.settings.update(
        wait_for_image_caption=True, image_caption_wait_timeout=value
    )
    timeout = captions.cache.cfg(message())["image_caption_wait_timeout"]
    assert type(timeout) is int and timeout == seconds


@pytest.mark.parametrize("result", ["", "  ", RuntimeError("unavailable")])
@pytest.mark.parametrize("late", [False, True])
async def test_missing_caption_only_leaves_placeholder(captions, result, late):
    c = captions
    c.settings.update(
        wait_for_image_caption=True, image_caption_wait_timeout=0 if late else 5
    )
    a = await c.start("A", Plain("words"))
    waiting = asyncio.create_task(c.history())
    await asyncio.sleep(0)
    assert waiting.done() == late
    if isinstance(result, Exception):
        c.gates["A"].set_exception(result)
    else:
        c.gates["A"].set_result(result)
    await a
    history = await asyncio.wait_for(waiting, 1)
    assert "[Image]" in history and "words" in history
    assert not await c.history()


@pytest.mark.parametrize(
    "overrides",
    [
        {"image_caption": False},
        {"image_caption_provider_id": ""},
        {"wait_for_image_caption": "false"},
    ],
)
async def test_wait_requires_enabled_caption_provider_and_explicit_opt_in(
    captions, overrides
):
    c = captions
    c.settings["wait_for_image_caption"] = True
    c.settings.update(overrides)
    assert c.cache.cfg(message())["wait_for_image_caption"] is False


async def test_competing_hooks_cannot_inject_the_same_caption_twice(captions):
    c = captions
    c.settings["wait_for_image_caption"] = True
    a = await c.start("A")
    earlier = await c.receive(message(Plain("first question")))
    later = await c.receive(message(Plain("last question")))
    waiting = [asyncio.create_task(c.history(event)) for event in (later, earlier)]
    await asyncio.sleep(0)
    assert all(not task.done() for task in waiting)
    c.gates["A"].set_result("single caption")
    await a
    histories = "".join(await asyncio.gather(*waiting))
    assert histories.count("single caption") == 1
    assert "last question" not in histories
    assert not await c.history()
