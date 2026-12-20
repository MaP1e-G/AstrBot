"""Keep direct group images out of text-only steering in the native runtime."""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from astrbot.core.platform.astr_message_event import AstrMessageEvent


ADMISSION_TIMEOUT = 3.0
MAX_PENDING = 32
_REJECTED_TTL = 60


class GroupImageOrder:
    """Track only the interval before admission, never a second execution queue."""

    def __init__(self) -> None:
        self.pending: dict[asyncio.Future, str] = {}
        self.latest: dict[str, asyncio.Future] = {}
        self.closed = False

    def clear(self) -> None:
        """Release any admissions waiting on a retired group buffer."""
        self.closed = True
        for signal in self.pending:
            if not signal.done():
                signal.set_result(None)
        self.pending.clear()
        self.latest.clear()

    def forget(self, sender: str, signal: asyncio.Future) -> None:
        """Expire only the matching image, preserving newer registrations."""
        if self.latest.get(sender) is signal:
            del self.latest[sender]


class GroupImageTurn:
    """An event-local decision. The group retains no event or media references."""

    def __init__(self, order: GroupImageOrder, sender: str, *, direct: bool) -> None:
        self.order = order
        self.sender = sender
        self.direct = direct
        self.settle: Callable[[AstrMessageEvent], Awaitable[None]] | None = None
        self.discard: Callable[[], None] | None = None
        self.enqueued = False
        self.rejected = False
        self.timed_out = False
        self.finished = False
        self.previous = order.latest.get(sender)
        self.signal = asyncio.get_running_loop().create_future()
        self.before = ()
        if sender and (direct or self.previous is not None):
            if len(order.pending) >= MAX_PENDING:
                self.rejected = True
                if direct:
                    order.latest[sender] = self.signal
                return
            # Freeze all earlier, still unresolved inputs. Rejection of a second
            # image must not hide a first image still inside a plugin hook.
            self.before = tuple(
                f for f, owner in order.pending.items() if owner == sender
            )
            order.pending[self.signal] = sender
            if direct or self.before:
                order.latest[sender] = self.signal

    async def wait_for_admission(self) -> bool:
        """Wait only for earlier same-sender registrations, never for replies."""
        if self.before:
            _, pending = await asyncio.wait(self.before, timeout=ADMISSION_TIMEOUT)
            if pending:
                self.timed_out = True
                self.rejected = True
        return not self.rejected and not self.order.closed

    def admitted(self) -> None:
        """Wake followers immediately after the host has accepted this turn."""
        self.enqueued = True
        if self.previous and self.order.latest.get(self.sender) is self.previous:
            self.order.latest[self.sender] = self.signal
        self.release()

    def release(self) -> None:
        """Stop blocking later admissions before any background caption work."""
        if (
            self.order.pending.pop(self.signal, None) is not None
            and not self.signal.done()
        ):
            self.signal.set_result(None)

    def close(self, *, aborted: bool = False) -> None:
        """Release waiters on every exit, including cancellation before admission."""
        if self.finished:
            return
        self.finished = True
        self.release()
        if self.order.latest.get(self.sender) is self.signal:
            if self.enqueued and not aborted and not self.rejected:
                self.order.forget(self.sender, self.signal)
            else:
                # A rejected image must not route the next question to an older
                # active turn, even when both messages came from the same author.
                asyncio.get_running_loop().call_later(
                    _REJECTED_TTL,
                    self.order.forget,
                    self.sender,
                    self.signal,
                    context=contextvars.Context(),
                )
        if self.discard:
            self.discard()
        self.settle = self.discard = None


def image_turn(event: AstrMessageEvent) -> GroupImageTurn | None:
    """Return the registration owned by this particular message."""
    value = getattr(event, "_group_image_turn", None)
    return value if isinstance(value, GroupImageTurn) else None


def can_steer_image(
    current: GroupImageTurn | None, target: GroupImageTurn | None
) -> bool:
    """Allow only a known author's later text into their exact active image turn."""
    if current and (current.direct or current.before):
        return False
    if (target and target.direct) or (current and current.previous):
        return bool(
            target
            and current
            and current.sender
            and current.sender == target.sender
            and current.previous is target.signal
            and current.order.latest.get(current.sender) is target.signal
        )
    return True
