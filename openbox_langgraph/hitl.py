"""OpenBox LangGraph SDK — Human-in-the-loop (HITL) approval polling."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TypeVar

from openbox_langgraph.client import ApprovalPollParams, GovernanceClient
from openbox_langgraph.errors import (
    ApprovalExpiredError,
    ApprovalRejectedError,
    ApprovalTimeoutError,
    GovernanceBlockedError,
)
from openbox_langgraph.types import HITLConfig, Verdict, verdict_should_stop

_logger = logging.getLogger(__name__)
_T = TypeVar("_T")
# The synchronous Core client has no per-poll timeout. Bound the number of
# outstanding reads even when the caller stops waiting before the transport.
_POLL_EXECUTOR = ThreadPoolExecutor(thread_name_prefix="openbox-approval")

# ponytail: only when Core reported no approval expiry and no max_wait_ms is set,
# so an approval with no known lifetime cannot hang the run.
_FALLBACK_MAX_WAIT_S = 300.0


def _expiry(value: str | None) -> float | None:
    """``approval_expiration_time`` as epoch seconds — ISO ``Z``/offset or the DB
    ``YYYY-MM-DD HH:MM:SS`` form (naive = UTC) — or None when absent or unreadable."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00").replace(" ", "T"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


class ApprovalDeadline:
    """When an approval wait ends, fail-closed, if no decision has come.

    The approval lives as long as Core keeps it: its ``approval_expiration_time``
    from the verdict, moved by every poll that carries one. Once that passes with
    no terminal answer (polls failing or still pending), the approval is expired
    (``ApprovalExpiredError``), never allowed. ``HITLConfig.max_wait_ms`` is an
    optional hard cap (``ApprovalTimeoutError``); with no cap and no known expiry
    a 300 s fallback applies. Either way the waiting operation does not run.
    """

    def __init__(self, config: HITLConfig, expires_at: str | None, what: str) -> None:
        self._started = time.monotonic()
        self._expires_at = _expiry(expires_at)
        self._cap_ms = config.max_wait_ms
        self._what = what

    def update(self, expires_at: str | None) -> None:
        self._expires_at = _expiry(expires_at) or self._expires_at

    def _limit_s(self) -> float | None:
        if self._cap_ms is not None:
            return self._cap_ms / 1000.0
        return None if self._expires_at is not None else _FALLBACK_MAX_WAIT_S

    def check(self) -> None:
        """Raise once the approval has expired or the wait limit is spent."""
        if self._expires_at is not None and time.time() >= self._expires_at:
            raise ApprovalExpiredError(f"Approval expired for {self._what}")
        self._remaining_s()

    def _remaining_s(self) -> float | None:
        """Only the caller's budget. Core may still return a decision at expiry."""
        limit = self._limit_s()
        if limit is None:
            return None
        remaining = self._started + limit - time.monotonic()
        if remaining <= 0:
            raise ApprovalTimeoutError(limit * 1000.0)
        return remaining

    async def poll(self, request: Callable[[], Awaitable[_T]]) -> _T:
        remaining = self._remaining_s()
        if remaining is None:
            return await request()
        timer = asyncio.timeout(remaining)
        try:
            async with timer:
                response = await request()
        except TimeoutError as exc:
            if not timer.expired():
                raise
            raise ApprovalTimeoutError(self._limit_ms()) from exc
        # A blocked event loop or a transport that ignored cancellation can
        # return a late ALLOW before the event loop delivers the timeout.
        self._remaining_s()
        return response

    def poll_sync(self, request: Callable[[], _T]) -> _T:
        if self._remaining_s() is None:
            return request()

        def send() -> _T:
            self._remaining_s()  # The call may have waited in the executor queue.
            return request()

        future = _POLL_EXECUTOR.submit(copy_context().run, send)
        try:
            response = future.result(timeout=self._remaining_s())
        except TimeoutError as exc:
            if future.done():
                self._remaining_s()
                raise
            raise ApprovalTimeoutError(self._limit_ms()) from exc
        finally:
            future.cancel()  # Discard queued work; a running read cannot release the tool.
        self._remaining_s()
        return response

    def _limit_ms(self) -> float:
        limit = self._limit_s()
        assert limit is not None
        return limit * 1000.0

    def pause(self, poll_interval_s: float) -> float:
        """Seconds to the next poll, waking exactly at the expiry or the limit."""
        waits = [poll_interval_s]
        if self._expires_at is not None:
            waits.append(self._expires_at - time.time())
        limit = self._limit_s()
        if limit is not None:
            waits.append(self._started + limit - time.monotonic())
        return max(min(waits), 0.0)


def refuse_when_disabled(config: HITLConfig, what: str) -> None:
    """With ``hitl.enabled`` off, a REQUIRE_APPROVAL is never waited on: it is
    rejected and the operation does not run (as in the CrewAI and Mastra SDKs)."""
    if not config.enabled:
        raise ApprovalRejectedError(
            f"Approval required for {what}, but HITL is disabled (hitl.enabled=False); "
            "the operation does not run"
        )


def log_failed_poll(what: str) -> None:
    _logger.error(
        "OpenBox approval poll failed for %s; the operation stays held until the "
        "approval is decided or expires",
        what,
    )


@dataclass
class HITLPollParams:
    """Parameters for the HITL polling loop."""

    workflow_id: str
    run_id: str
    activity_id: str
    activity_type: str


async def poll_until_decision(
    client: GovernanceClient,
    params: HITLPollParams,
    config: HITLConfig,
    expires_at: str | None = None,
) -> None:
    """Block until governance approves, rejects, or the approval runs out.

    Resolves (returns None) when approval is granted (ALLOW verdict). Waits at
    most as long as the approval lives (``expires_at``, the verdict's
    ``approval_expiration_time``) or ``config.max_wait_ms`` — see
    ``ApprovalDeadline``. A failed poll is logged at ERROR and retried.

    Raises:
        ApprovalExpiredError: The approval expired (server-side, or its expiry
            passed with no terminal answer).
        ApprovalTimeoutError: The wait limit ran out with the approval pending.
        ApprovalRejectedError: When approval is explicitly rejected, or at once
            when ``config.enabled`` is False (nothing is polled).
        GovernanceBlockedError: When verdict is BLOCK.
    """
    what = f"{params.activity_type} (activity_id={params.activity_id})"
    refuse_when_disabled(config, what)
    deadline = ApprovalDeadline(config, expires_at, what)
    poll_params = ApprovalPollParams(
        workflow_id=params.workflow_id,
        run_id=params.run_id,
        activity_id=params.activity_id,
    )
    while True:
        await asyncio.sleep(deadline.pause(config.poll_interval_ms / 1000.0))
        response = await deadline.poll(lambda: client.poll_approval(poll_params))

        if response is None:
            log_failed_poll(what)
        else:
            verdict = response.verdict
            reason = response.reason

            # Allow before expired: Core reports the approval's expiry with every
            # answer, so a decision made in the last poll interval arrives as allow
            # plus a past expiry. It is still an approval (PROD-1246, as the base SDK).
            if verdict == Verdict.ALLOW:
                return

            if response.expired:
                raise ApprovalExpiredError(f"Approval expired for {what}")

            # HALT or any stop verdict → rejected
            if verdict_should_stop(verdict):
                msg = reason or f"Approval rejected for {params.activity_type}"
                raise ApprovalRejectedError(msg)

            # BLOCK specifically
            if verdict == Verdict.BLOCK:
                msg = reason or f"Approval rejected for {params.activity_type}"
                raise GovernanceBlockedError("block", msg, params.activity_id)

            # Still pending (REQUIRE_APPROVAL / CONSTRAIN)
            deadline.update(response.approval_expiration_time)

        deadline.check()
