import asyncio
import datetime
import json
import random
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from functools import partial

from astrbot import logger
from astrbot.api import star
from astrbot.api.event import AstrMessageEvent
from astrbot.api.message_components import (
    At,
    AtAll,
    Face,
    File,
    Forward,
    Image,
    Json,
    Plain,
    Record,
    Reply,
    Video,
)
from astrbot.api.platform import MessageType
from astrbot.api.provider import Provider, ProviderRequest
from astrbot.core.agent.message import TextPart
from astrbot.core.astrbot_config_mgr import AstrBotConfigManager
from astrbot.core.config.runtime import current_message_config
from astrbot.core.group_images import GroupImageOrder, GroupImageTurn, image_turn

"""
Group chat context awareness.
"""

GROUP_HISTORY_HEADER = (
    "<system_reminder>"
    "You are in a group chat. "
    "Belows are group chat context after your last reply:\n"
    "--- BEGIN CONTEXT---\n"
)
GROUP_HISTORY_FOOTER = "\n--- END CONTEXT ---\n</system_reminder>"
DEFAULT_GROUP_MESSAGE_MAX_CNT = 1000


_LATE_CAPTION_TTL = 300


@dataclass(slots=True, eq=False)
class _GroupRecord:
    """One message in registration order; only running captions have a waiter."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    parts: list[str] = field(default_factory=list)
    caption_done: asyncio.Future[None] | None = None
    late_until: float | None = None
    deferred: bool = False

    def take_text(self) -> str:
        """Consume rendered parts once, leaving room for captions arriving later."""
        text = "".join(self.parts)
        self.parts.clear()
        return text

    def finish(self) -> None:
        """Release readers without cancelling the event producing the caption."""
        if self.caption_done is not None:
            if not self.caption_done.done():
                self.caption_done.set_result(None)
            self.caption_done = None


class GroupChatContext:
    def __init__(self, acm: AstrBotConfigManager, context: star.Context) -> None:
        self.acm = acm
        self.context = context
        self.raw_records: dict[str, deque[_GroupRecord]] = defaultdict(deque)
        self._image_orders: dict[str, GroupImageOrder] = defaultdict(GroupImageOrder)

    def cfg(self, event: AstrMessageEvent):
        cfg = self.context.get_config(umo=event.unified_msg_origin)
        group_context_cfg = cfg["provider_ltm_settings"]
        image_caption_prompt = group_context_cfg.get("image_caption_prompt")
        if (
            not isinstance(image_caption_prompt, str)
            or not image_caption_prompt.strip()
        ):
            image_caption_prompt = cfg["provider_settings"]["image_caption_prompt"]
        image_caption_provider_id = group_context_cfg.get("image_caption_provider_id")
        image_caption = group_context_cfg["image_caption"] and bool(
            image_caption_provider_id
        )
        active_reply = group_context_cfg["active_reply"]
        enable_active_reply = active_reply.get("enable", False)
        ar_method = active_reply["method"]
        ar_possibility = active_reply["possibility_reply"]
        ar_prompt = active_reply.get("prompt", "")
        ar_whitelist = active_reply.get("whitelist", [])
        # Match the dashboard's integer conversion, but never treat a boolean
        # as seconds or allow a bad value to hold the session lock indefinitely.
        timeout = group_context_cfg.get("image_caption_wait_timeout", 5)
        try:
            timeout = 5 if isinstance(timeout, bool) else max(0, min(int(timeout), 60))
        except (TypeError, ValueError, OverflowError):
            timeout = 5
        return {
            "defer_image_caption": image_caption
            and group_context_cfg.get("group_icl_enable") is True
            and group_context_cfg.get("defer_image_caption") is True
            and cfg["provider_settings"].get("enable", True)
            and cfg.get("agent", {}).get("runtime", "astrbot") in ("astrbot", "local"),
            "group_message_max_cnt": _positive_int(
                group_context_cfg.get(
                    "group_message_max_cnt",
                    DEFAULT_GROUP_MESSAGE_MAX_CNT,
                ),
                DEFAULT_GROUP_MESSAGE_MAX_CNT,
            ),
            "wait_for_image_caption": image_caption
            and group_context_cfg.get("wait_for_image_caption") is True,
            "image_caption_wait_timeout": timeout,
            "image_caption": image_caption,
            "image_caption_prompt": image_caption_prompt,
            "image_caption_provider_id": image_caption_provider_id,
            "enable_active_reply": enable_active_reply,
            "ar_method": ar_method,
            "ar_possibility": ar_possibility,
            "ar_prompt": ar_prompt,
            "ar_whitelist": ar_whitelist,
        }

    async def get_image_caption(
        self,
        image_url: str,
        image_caption_provider_id: str,
        image_caption_prompt: str,
    ) -> str:
        if not image_caption_provider_id:
            provider = await self.context.get_using_provider_async()
        else:
            provider = self.context.get_provider_by_id(image_caption_provider_id)
            if not provider:
                raise Exception(f"没有找到 ID 为 {image_caption_provider_id} 的提供商")
        if not isinstance(provider, Provider):
            raise Exception(f"提供商类型错误({type(provider)})，无法获取图片描述")
        # Passive group image captioning is best-effort; fail fast on errors.
        response = await provider.text_chat(
            prompt=image_caption_prompt,
            session_id=uuid.uuid4().hex,
            image_urls=[image_url],
            persist=False,
            request_max_retries=1,
        )
        return response.completion_text

    async def need_active_reply(self, event: AstrMessageEvent) -> bool:
        cfg = self.cfg(event)
        if not cfg["enable_active_reply"]:
            return False
        if event.get_message_type() != MessageType.GROUP_MESSAGE:
            return False
        if event.is_at_or_wake_command:
            return False
        if cfg["ar_whitelist"] and (
            event.unified_msg_origin not in cfg["ar_whitelist"]
            and (
                event.get_group_id() and event.get_group_id() not in cfg["ar_whitelist"]
            )
        ):
            return False
        match cfg["ar_method"]:
            case "possibility_reply":
                return random.random() < cfg["ar_possibility"]
        return False

    async def remove_session(self, event: AstrMessageEvent) -> int:
        return self.clear_session(event.unified_msg_origin)

    def clear_session(self, umo: str) -> int:
        """Discard pending observations for one message origin.

        Args:
            umo: Unified message origin whose conversation was cleared.

        Returns:
            Number of discarded observations.
        """
        records = self.raw_records.pop(umo, None)
        if order := self._image_orders.pop(umo, None):
            order.clear()
        for record in records or ():
            if isinstance(record, _GroupRecord):
                record.finish()
        return len(records) if records else 0

    def clear_platform(self, platform_id: str) -> None:
        """Discard all buffered observations owned by one adapter instance.

        Args:
            platform_id: Exact platform instance ID being cleaned up.
        """
        for umo in self.raw_records.keys() | self._image_orders.keys():
            if umo.partition(":")[0] == platform_id:
                self.clear_session(umo)

    def clear_all(self) -> None:
        """Release waiting readers when the builtin plugin unloads."""
        for umo in self.raw_records.keys() | self._image_orders.keys():
            self.clear_session(umo)

    async def handle_message(
        self, event: AstrMessageEvent, *, proactive: bool = False
    ) -> None:
        """Record group history and defer eligible pictures to their own request.

        Args:
            event: Incoming group message before main request preparation.
            proactive: Whether this message was selected for an active reply.
        """
        if event.get_message_type() != MessageType.GROUP_MESSAGE:
            return

        umo = event.unified_msg_origin
        cfg = self.cfg(event)
        records = self.raw_records[umo]
        record = _GroupRecord()
        if cfg["defer_image_caption"]:
            direct = event.is_at_or_wake_command and any(
                isinstance(c, Image) for c in event.get_messages()
            )
            sender = event.get_sender_id()
            if not sender.strip():
                sender = ""
            order = self._image_orders[umo]
            if (
                direct
                or proactive
                or (event.is_at_or_wake_command and sender in order.latest)
            ):
                image = GroupImageTurn(order, sender, direct=direct)
                event._group_image_turn = image
                record.deferred = True
        early = cfg["wait_for_image_caption"] or record.deferred
        if early:
            # Reserve the observation before the first image I/O. Other events
            # can now see it even if their own captions finish sooner.
            records.append(record)
            _trim_left(records, cfg["group_message_max_cnt"])
        try:
            text = await self._format_message(event, cfg, record)
        except BaseException:
            if record in records:
                records.remove(record)
            raise
        finally:
            record.finish()

        if self.raw_records.get(umo) is not records:
            return
        if not early:
            # Preserve completion order when waiting is disabled.
            records.append(record)
            _trim_left(records, cfg["group_message_max_cnt"])
        event.set_extra("_group_context_record_id", record.id)
        logger.debug(f"group_chat_context | {umo} | {text}")

    async def on_req_llm(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        """Consume only observations preceding this message in its own session."""
        umo = event.unified_msg_origin
        record_id = event.get_extra("_group_context_record_id", None)
        records = self.raw_records.get(umo)
        if not isinstance(record_id, str) or not records:
            return

        # Freeze the boundary before yielding. Never wait for a main turn,
        # a steering receipt, or a caption that still needs to be dispatched.
        pending = []
        now = time.monotonic()
        for record in records:
            if record.id == record_id:
                break
            if record.deferred:
                continue
            # Once a turn has used the placeholder, later turns may pick up
            # the description but must not spend another budget waiting for it.
            if record.caption_done is not None and record.late_until is None:
                pending.append(record.caption_done)
        else:
            return

        if pending:
            cfg = self.cfg(event)
            timeout = cfg["image_caption_wait_timeout"]
            if cfg["wait_for_image_caption"] and timeout > 0:
                # One budget for the snapshot. asyncio.wait leaves the producers
                # untouched on timeout or cancellation of the requesting turn.
                _, unfinished = await asyncio.wait(pending, timeout=timeout)
                logger.debug(
                    "Group caption wait: %d earlier messages, %d unfinished, %.0f ms",
                    len(pending),
                    len(unfinished),
                    (time.monotonic() - now) * 1000,
                )
                if self.raw_records.get(umo) is not records or not any(
                    r.id == record_id for r in records
                ):
                    return

        # No awaits while consuming. A competing hook may already have taken
        # some history. Keep outstanding supplements in their original order.
        history = []
        late = []
        now = time.monotonic()
        while records:
            record = records.popleft()
            if record.id == record_id:
                record.deferred = False
                break
            if record.deferred:
                late.append(record)
                continue
            if record.late_until is not None and record.late_until <= now:
                record.finish()
                continue
            if text := record.take_text():
                history.append(text)
            if record.caption_done is not None:
                if record.late_until is None:
                    record.late_until = now + _LATE_CAPTION_TTL
                late.append(record)
        records.extendleft(reversed(late))

        if history:
            req.extra_user_content_parts.append(
                TextPart(text=_format_group_history_block(history))
            )

    async def _format_message(
        self, event: AstrMessageEvent, cfg: dict, record: _GroupRecord | None = None
    ) -> str:
        datetime_str = datetime.datetime.now().strftime("%H:%M:%S")
        sender = f"[{event.message_obj.sender.nickname}/{datetime_str}]: "
        parts = [sender]
        directed = ""
        images = []
        for comp in event.get_messages():
            if isinstance(comp, Plain):
                parts.append(f" {comp.text}")
            elif isinstance(comp, Image):
                if cfg["image_caption"]:
                    images.append((len(parts), comp.url or comp.file))
                parts.append(" [Image]")
            elif isinstance(comp, Json):
                card_data = comp.data
                if isinstance(card_data, dict) and isinstance(
                    card_data.get("data"), str
                ):
                    try:
                        nested_data = json.loads(card_data["data"])
                        if isinstance(nested_data, dict):
                            card_data = nested_data
                    except json.JSONDecodeError:
                        pass

                detail = {}
                if isinstance(card_data, dict):
                    meta = card_data.get("meta")
                    if isinstance(meta, dict):
                        candidate = meta.get("detail_1") or meta.get("news")
                        if isinstance(candidate, dict):
                            detail = candidate

                fields = []
                for label, value in (
                    ("Title", detail.get("title")),
                    ("Description", detail.get("desc")),
                    ("URL", detail.get("qqdocurl") or detail.get("jumpUrl")),
                ):
                    if isinstance(value, str) and value.strip():
                        normalized = " ".join(value.split())
                        fields.append(f"{label}: {_truncate_reply_text(normalized)}")
                suffix = f": {'; '.join(fields)}" if fields else ""
                parts.append(f" [Shared Card{suffix}]")
            elif isinstance(comp, At):
                is_at_self = str(comp.qq) in (
                    event.get_self_id(),
                    "all",
                )
                if is_at_self:
                    directed += "⚠️[DIRECTED AT YOU] "
                parts.append(f" [At: {comp.name}]")
            elif isinstance(comp, Reply):
                if comp.message_str:
                    parts.append(
                        f" [Quote({comp.sender_nickname}: {_truncate_reply_text(comp.message_str)})]"
                    )
                elif comp.chain:
                    chain_desc = _describe_chain(comp.chain)
                    parts.append(f" [Quote({comp.sender_nickname}: {chain_desc})]")
                else:
                    parts.append(" [Quote]")

        # Keep the media references local to their source pipeline. Publish
        # text and placeholders before awaiting any image in a mixed message.
        parts[0] += directed
        if record is None:
            record = _GroupRecord()
        record.parts = parts
        if record.deferred:
            image = image_turn(event)
            assert image is not None
            records = self.raw_records[event.unified_msg_origin]

            def discard() -> None:
                if record.deferred and record in records:
                    records.remove(record)

            image.discard = discard
            image.settle = partial(self._settle_image, record, cfg, sender, images)
            return "".join(parts)
        await self._describe_images(record, cfg, sender, images)
        return "".join(parts)

    async def _settle_image(
        self,
        record: _GroupRecord,
        cfg: dict,
        sender: str,
        images: list[tuple[int, str | None]],
        event: AstrMessageEvent,
    ) -> None:
        # The native session owns an accepted turn even if admission or a
        # later hook stops it before history injection. Do not retry through
        # a different provider after that handoff.
        image = image_turn(event)
        assert image is not None
        if (
            not record.deferred
            or image.order.closed
            or event.get_extra("agent_stop_requested")
        ):
            return
        if record not in self.raw_records.get(event.unified_msg_origin, ()):
            return
        if event.get_extra("_follow_up_captured"):
            # Steering already delivered the text. Only supplement its images.
            record.parts.clear()
        record.deferred = False
        if image.rejected or image.enqueued or not images:
            return
        try:
            await self._describe_images(record, cfg, sender, images, event)
            if event.get_extra("agent_stop_requested"):
                record.parts.clear()
        except BaseException:
            records = self.raw_records.get(event.unified_msg_origin)
            if records and record in records:
                records.remove(record)
            raise
        finally:
            record.finish()

    async def _describe_images(
        self,
        record: _GroupRecord,
        cfg: dict,
        sender: str,
        images: list[tuple[int, str | None]],
        event: AstrMessageEvent | None = None,
    ) -> None:
        parts = record.parts
        supplement = not parts
        waitable = images and (cfg.get("wait_for_image_caption") or event is not None)
        if waitable:
            record.caption_done = asyncio.get_running_loop().create_future()
        for index, url in images:
            if waitable and record.caption_done is None:
                # Evicted or cleared while the previous image was being described.
                break
            try:
                if event is not None:
                    umo = event.unified_msg_origin
                    scope = current_message_config.get()
                    if (
                        scope is None
                        or not scope.active
                        or scope.umo != umo
                        or event.get_extra("agent_stop_requested")
                        or record not in self.raw_records.get(umo, ())
                        or scope.context.astrbot_config_id
                        != self.acm.get_conf_info(umo)["id"]
                    ):
                        break
                    live = self.acm.get_live_conf(umo)
                    settings = live["provider_ltm_settings"]
                    if (
                        settings.get("group_icl_enable") is not True
                        or settings.get("image_caption") is not True
                        or settings.get("defer_image_caption") is not True
                        or settings.get("image_caption_provider_id")
                        != cfg["image_caption_provider_id"]
                        or not live["provider_settings"].get("enable", True)
                        or live.get("agent", {}).get("runtime", "astrbot")
                        not in ("astrbot", "local")
                    ):
                        break
                if not url:
                    raise ValueError("Empty image URL")
                caption = await self.get_image_caption(
                    url, cfg["image_caption_provider_id"], cfg["image_caption_prompt"]
                )
            except Exception as e:
                logger.error(f"Failed to caption group image: {e}")
                if not waitable:
                    parts[index] = ""
                continue
            if waitable and (not caption or not caption.strip()):
                continue
            if record.late_until is None and not supplement:
                parts[index] = f" [Image: {caption}]"
            else:
                if not parts:
                    parts.append(sender + "[Additional image description]")
                parts.append(f" [Image: {caption}]")


_MAX_REPLY_TEXT_LENGTH = 200


def _describe_chain(chain: list) -> str:
    """Summarize message chain content for quoted reply display."""
    desc = []
    for c in chain:
        if isinstance(c, Plain) and getattr(c, "text", None):
            desc.append(c.text)
        elif isinstance(c, Image):
            desc.append("[Image]")
        elif isinstance(c, At):
            name = getattr(c, "name", "") or getattr(c, "qq", "")
            desc.append(f"[At: {name}]")
        elif isinstance(c, Record):
            desc.append("[Voice]")
        elif isinstance(c, Video):
            desc.append("[Video]")
        elif isinstance(c, File):
            desc.append(f"[File: {getattr(c, 'name', '') or ''}]")
        elif isinstance(c, Forward):
            desc.append("[Forward]")
        elif isinstance(c, AtAll):
            desc.append("[At: All]")
        elif isinstance(c, Face):
            desc.append(f"[Sticker: {getattr(c, 'id', '')}]")
        elif isinstance(c, Reply):
            desc.append("[Quote]")
        else:
            desc.append(f"[{c.__class__.__name__}]")
    return "".join(desc) or "[Unknown]"


def _truncate_reply_text(text: str) -> str:
    """Truncate overly long quoted reply text."""
    if len(text) <= _MAX_REPLY_TEXT_LENGTH:
        return text
    return text[:_MAX_REPLY_TEXT_LENGTH] + "..."


def _positive_int(value, fallback: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return fallback
    return parsed if parsed > 0 else fallback


def _trim_left(records: deque[_GroupRecord], max_records: int) -> None:
    while len(records) > max_records:
        records.popleft().finish()


def _format_group_history_block(records: list[str]) -> str:
    return GROUP_HISTORY_HEADER + "\n".join(records) + GROUP_HISTORY_FOOTER
