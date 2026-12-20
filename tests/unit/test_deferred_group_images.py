"""Group caption dispatch, ordering and cleanup without a live provider."""

import asyncio
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from astrbot.api.message_components import At, Image, Plain
from astrbot.api.provider import ProviderRequest
from astrbot.builtin_stars.astrbot.group_chat_context import GroupChatContext
from astrbot.builtin_stars.astrbot.main import Main
from astrbot.core import group_images
from astrbot.core.config.default import DEFAULT_CONFIG
from astrbot.core.group_images import can_steer_image, image_turn
from astrbot.core.pipeline.context import PipelineContext
from astrbot.core.pipeline.process_stage.method.agent_sub_stages import internal
from astrbot.core.pipeline.scheduler import PipelineScheduler
from astrbot.core.platform.astr_message_event import (
    AstrMessageEvent,
    current_message_event,
)
from astrbot.core.platform.astrbot_message import AstrBotMessage, MessageMember
from astrbot.core.platform.message_type import MessageType
from astrbot.core.platform.platform_metadata import PlatformMetadata

pytestmark = pytest.mark.asyncio


def message(name="", *, text="question", sender="a", wake=True):
    msg = AstrBotMessage()
    msg.type = MessageType.GROUP_MESSAGE
    msg.self_id = "bot"
    msg.sender = MessageMember(user_id=sender, nickname=sender)
    msg.message = [Plain(text)] + ([Image(file=name)] if name else [])
    event = AstrMessageEvent(text, msg, PlatformMetadata("test", "", "test"), "room")
    event.is_at_or_wake_command = wake
    return event


@pytest.fixture
def env():
    settings = dict(DEFAULT_CONFIG["provider_ltm_settings"])
    settings.update(
        group_icl_enable=True,
        image_caption=True,
        image_caption_provider_id="vision",
        defer_image_caption=True,
    )
    config = dict(DEFAULT_CONFIG, provider_ltm_settings=settings)
    acm = SimpleNamespace(
        _create_message_config=lambda _: (config, frozenset()),
        get_live_conf=lambda _: config,
        get_conf_info=lambda _: {"id": "test"},
    )
    context = SimpleNamespace(get_config=lambda **kw: config, astrbot_config_mgr=acm)
    main = Main.__new__(Main)
    main.context = context
    cache = main.group_chat_context = GroupChatContext(acm, context)
    scheduler = PipelineScheduler(
        PipelineContext(config, SimpleNamespace(context=context), "test")
    )
    calls = []

    async def describe(name, *_):
        event = current_message_event.get()
        assert event._execution_active
        calls.append((event, name))
        return "photo " + name

    cache.get_image_caption = describe

    async def request(event=None):
        if event is None:
            event = message(sender="reader")
            await cache.handle_message(event)
        req = ProviderRequest()
        await main.decorate_llm_req(event, req)
        return "".join(p.text for p in req.extra_user_content_parts)

    async def run(event, action=None):
        async def process(current):
            async for _ in main.on_message(current):
                pass
            if action:
                await action(current)

        scheduler.stages = [SimpleNamespace(process=process)]
        await scheduler.execute(event)

    return SimpleNamespace(
        main=main,
        pipeline=scheduler.ctx,
        settings=settings,
        config=config,
        calls=calls,
        cache=cache,
        context=context,
        run=run,
        request=request,
    )


@pytest_asyncio.fixture
async def stage(env):
    runtime = SimpleNamespace(active_turn=lambda _: None)
    env.pipeline.agent_runtimes["astrbot"] = runtime
    owner = internal.InternalAgentSubStage()
    await owner.initialize(env.pipeline)
    return owner


async def test_missing_wake_prefix_preserves_caption_and_order_guard(env, stage):
    pic = message("A", text="no prefix")

    released = []

    async def dispatch(event):
        assert not [item async for item in stage.process(event, "/ai")]
        released.append(image_turn(event).signal.done())

    await env.run(pic, dispatch)
    assert env.calls == [(pic, "A")]
    assert released == [True]
    assert image_turn(pic).order.latest["a"] is image_turn(pic).signal
    assert "photo A" in await env.request()
    assert not await env.request()


async def test_denied_admission_does_not_fall_back_to_caption(env, stage, monkeypatch):
    monkeypatch.setattr(internal, "prepare_agent_input", AsyncMock(return_value=None))

    async def denied(event):
        assert not [item async for item in stage.process(event, "")]

    await env.run(message("private"), denied)
    assert not env.calls
    assert "[Image]" in await env.request()


async def test_timeout_releases_before_yielding_feedback(env, stage, monkeypatch):
    monkeypatch.setattr(group_images, "ADMISSION_TIMEOUT", 0)
    first, follow = message("A"), message()
    await env.cache.handle_message(first)
    await env.cache.handle_message(follow)
    try:
        async with aclosing(stage.process(follow, "")) as responses:
            await anext(responses)
            assert image_turn(follow).timed_out
            assert image_turn(follow).signal.done()
            assert not image_turn(first).signal.done()
    finally:
        image_turn(first).close()
        image_turn(follow).close()


@pytest.mark.parametrize("failure", ["full", "error"])
async def test_admission_released_before_platform_io(env, stage, monkeypatch, failure):
    pic = message("A")
    runtime = env.pipeline.agent_runtimes["astrbot"]
    session = SimpleNamespace(run_turn=AsyncMock(side_effect=asyncio.QueueFull))
    runtime.open_session = AsyncMock(return_value=session)
    prepare = AsyncMock(return_value=SimpleNamespace())
    if failure == "error":
        prepare.side_effect = RuntimeError("input preparation failed")
    monkeypatch.setattr(internal, "prepare_agent_input", prepare)
    observed = []

    async def inspect(*args):
        observed.append(image_turn(pic).signal.done())

    pic.send = inspect
    pic.stop_typing = inspect

    async def dispatch(event):
        assert not [item async for item in stage.process(event, "")]

    await env.run(pic, dispatch)
    assert observed == ([True] if failure == "full" else [True, True])
    assert not env.calls


async def test_empty_mention_fallback_does_not_block_the_waiter(env):
    first = message("A")
    await env.cache.handle_message(first)
    image_turn(first).admitted()
    event = message(text="")
    event.message_obj.message = [At(qq="bot")]
    env.context.get_locale = AsyncMock(return_value="en-US")
    env.context.conversation_manager = SimpleNamespace(
        get_curr_conversation_id=AsyncMock(side_effect=RuntimeError("unavailable"))
    )
    try:
        async with aclosing(env.main.handle_empty_mention(event)) as replies:
            reply = await anext(replies)
            assert not isinstance(reply, ProviderRequest)
            assert image_turn(event).signal.done()
            assert not image_turn(first).order.pending
    finally:
        image_turn(first).close()
        if item := image_turn(event):
            item.close()


async def test_enqueued_before_history_hook_does_not_retry_via_caption_provider(env):
    async def stop_before_hook(event):
        image_turn(event).admitted()
        event.stop_event()

    await env.run(message("protected"), stop_before_hook)
    assert not env.calls
    assert "[Image]" in await env.request()


async def test_ordinary_history_only_and_current_picture_left_for_native_request(env):
    a = message("A", wake=False)
    b = message("B")
    await env.run(a)

    async def consume(event):
        assert image_turn(event).direct
        assert "photo A" in await env.request(event)
        assert any(isinstance(c, Image) for c in event.get_messages())

    await env.run(b, consume)
    assert env.calls == [(a, "A")]
    assert not await env.request()


async def test_other_requests_skip_deferred_image_without_consuming_it(env):
    env.settings["wait_for_image_caption"] = True
    pic = message("A", text="earlier text")

    async def intercept(event):
        assert not await asyncio.wait_for(env.request(), 0.5)
        event.stop_event()

    await env.run(pic, intercept)
    assert env.calls == [(pic, "A")]
    history = await env.request()
    assert "photo A" in history and "earlier text" in history
    assert not await env.request()


@pytest.mark.parametrize("outcome", ["captured", "no_session", "consumed"])
async def test_proactive_picture_reuses_decision_and_backfills_at_most_once(
    env, outcome
):
    env.cache.need_active_reply = AsyncMock(return_value=True)
    env.context.get_using_provider_async = AsyncMock(return_value=object())
    env.context.conversation_manager = SimpleNamespace(
        get_curr_conversation_id=AsyncMock(return_value=None)
    )
    pic = message("A", text="already sent", wake=False)

    async def decide(event):
        assert not image_turn(event).direct
        if outcome == "captured":
            event.set_extra("_follow_up_captured", {"target_run_id": "first"})
        elif outcome == "consumed":
            await env.request(event)

    await env.run(pic, decide)
    env.cache.need_active_reply.assert_awaited_once()
    history = await env.request()
    assert len(env.calls) == int(outcome != "consumed")
    assert ("photo A" in history) == (outcome != "consumed")
    assert ("already sent" in history) == (outcome == "no_session")
    assert not await env.request()


@pytest.mark.parametrize(
    "reason", ["provider", "disabled", "full", "cancel", "stop", "clear", "exception"]
)
async def test_unsafe_or_rejected_backfill_never_calls_provider(env, reason):
    pic = message("secret")

    async def exit_early(event):
        if reason == "provider":
            env.settings["image_caption_provider_id"] = "other"
        elif reason == "disabled":
            env.settings["image_caption"] = False
        elif reason == "full":
            image_turn(event).rejected = True
        elif reason == "cancel":
            raise asyncio.CancelledError
        elif reason == "stop":
            event.set_extra("agent_stop_requested", True)
        elif reason == "exception":
            raise RuntimeError
        else:
            env.cache.clear_session(event.unified_msg_origin)

    if reason in ("cancel", "exception"):
        with pytest.raises(
            asyncio.CancelledError if reason == "cancel" else RuntimeError
        ):
            await env.run(pic, exit_early)
    else:
        await env.run(pic, exit_early)
    assert not env.calls
    assert not image_turn(pic).order.pending
    assert ("[Image]" in await env.request()) == (
        reason in ("provider", "disabled", "full")
    )


async def test_rejected_second_picture_does_not_hide_the_first_or_reopen_steering(env):
    async def register(event):
        await env.cache.handle_message(event)
        return image_turn(event)

    first = await register(message("1"))
    second = await register(message("2"))
    second.close(aborted=True)
    follow = await register(message(text="bottom right"))
    waiting = asyncio.create_task(follow.wait_for_admission())
    await asyncio.sleep(0)
    assert not waiting.done()
    first.admitted()
    assert await asyncio.wait_for(waiting, 0.5)
    assert not can_steer_image(follow, first)
    assert not can_steer_image(follow, None)
    follow.close()
    first.close()


async def test_same_sender_only_after_image_admission_and_no_intervening_picture(env):
    pic = message("1")
    await env.cache.handle_message(pic)
    active = image_turn(pic)
    active.admitted()
    for sender in ["other", "", "a"]:
        follow = message(sender=sender)
        await env.cache.handle_message(follow)
        item = image_turn(follow)
        assert can_steer_image(item, active) == (sender == "a")
        if item:
            item.close()
    assert can_steer_image(None, None)
    active.close()


async def test_timeout_and_clear_release_followers_without_cancelling_picture(
    env, monkeypatch
):
    pic, later = message("1"), message()
    await env.cache.handle_message(pic)
    await env.cache.handle_message(later)
    monkeypatch.setattr(group_images, "ADMISSION_TIMEOUT", 0)
    assert not await image_turn(later).wait_for_admission()
    assert not image_turn(pic).signal.done()
    env.cache.clear_session(pic.unified_msg_origin)
    assert not await image_turn(pic).wait_for_admission()
    assert not image_turn(pic).order.pending


async def test_feature_off_or_external_runtime_keeps_original_caption(env):
    for config in ({"runtime": "other"}, {"runtime": "astrbot"}):
        env.config["agent"] = config
        env.settings["defer_image_caption"] = config["runtime"] == "other"
        pic = message("A")
        await env.run(pic)
        assert image_turn(pic) is None
        assert env.calls.pop() == (pic, "A")


async def test_wait_during_backfill_uses_original_event_and_supplements_once(env):
    env.settings["wait_for_image_caption"] = True
    started, release = asyncio.Event(), asyncio.Event()
    pic = message("A", text="already sent", wake=False)
    env.cache.need_active_reply = AsyncMock(return_value=True)
    env.context.get_using_provider_async = AsyncMock(return_value=None)

    async def describe(name, *_):
        assert current_message_event.get() is pic
        started.set()
        await release.wait()
        return "photo " + name

    env.cache.get_image_caption = describe
    pic.set_extra("_follow_up_captured", {"target_run_id": "first"})
    task = asyncio.create_task(env.run(pic))
    await asyncio.wait_for(started.wait(), 1)
    asking = asyncio.create_task(env.request())
    await asyncio.sleep(0)
    assert not asking.done()
    release.set()
    await task
    history = await asyncio.wait_for(asking, 1)
    assert "photo A" in history and "already sent" not in history
    assert not await env.request()


async def test_backfill_rechecks_configuration_for_each_image(env):
    pic = message("A")
    pic.message_obj.message.append(Image(file="B"))

    async def describe(name, *_):
        env.calls.append(name)
        env.settings["image_caption"] = False
        return "described"

    env.cache.get_image_caption = describe
    await env.run(pic)
    assert env.calls == ["A"]
    history = await env.request()
    assert "described" in history and "[Image]" in history


async def test_rebound_profile_with_same_provider_cannot_take_over_backfill(env):
    async def rebind(event):
        env.cache.acm.get_conf_info = lambda _: {"id": "new-profile"}

    await env.run(message("A"), rebind)
    assert not env.calls
    assert "[Image]" in await env.request()


async def test_capacity_rejection_and_ordinary_images_during_admission(
    env, monkeypatch
):
    monkeypatch.setattr(group_images, "MAX_PENDING", 1)
    first = message("first")
    await env.cache.handle_message(first)
    ordinary = message("normal", wake=False)
    await env.run(ordinary)
    overflow = message("overflow", sender="b")
    await env.run(overflow)
    assert image_turn(overflow).rejected
    assert env.calls == [(ordinary, "normal")]
    image_turn(first).close()
    history = await env.request()
    assert "photo normal" in history and "[Image]" in history
