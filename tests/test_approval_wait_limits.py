"""An approval wait ends when the approval does; it never hangs and never allows.

The wait lasts as long as Core keeps the approval: its ``approval_expiration_time``
from the verdict, moved by every poll that carries one. When that passes with no
terminal answer — the approval endpoint down, or still pending — the wait ends
fail-closed and the held operation never runs. ``hitl.max_wait_ms`` is an
optional hard cap; with no cap and no expiry from Core a 300 s fallback applies.
Every failed poll is logged at ERROR. This holds for the entry wait (prompt and
WorkflowStarted), the consumer's waits, and the tool/hook waits.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, TypedDict

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from openbox_langgraph.client import GovernanceClient
from openbox_langgraph.config import initialize
from openbox_langgraph.errors import (
    ApprovalExpiredError,
    ApprovalRejectedError,
    ApprovalTimeoutError,
    GovernanceHaltError,
    OpenBoxError,
)
from openbox_langgraph.langgraph_handler import (
    OpenBoxLangGraphHandler,
    OpenBoxLangGraphHandlerOptions,
)

FAILED_POLL = "approval poll failed"


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _expires_in(seconds: float) -> str:
    return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


def _graph(effects: list[str], *, async_tool: bool = False) -> Any:
    if async_tool:

        @tool
        async def send_report(to: str) -> str:
            """Send the report."""
            effects.append("tool")
            return "sent"

    else:

        @tool
        def send_report(to: str) -> str:
            """Send the report."""
            effects.append("tool")
            return "sent"

    def agent(state):
        effects.append("llm")
        if any(m.type == "tool" for m in state["messages"]):
            return {"messages": [AIMessage(content="done")]}
        call = {"name": "send_report", "args": {"to": "cfo"}, "id": "c1"}
        return {"messages": [AIMessage(content="", tool_calls=[call])]}

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode([send_report]))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", lambda s: "tools" if s["messages"][-1].tool_calls else END)
    graph.add_edge("tools", "agent")
    return graph.compile()


def _core(needs_approval, verdict_extra: dict[str, Any], approval) -> Any:
    """Core: REQUIRE_APPROVAL (plus ``verdict_extra``) for events matching
    ``needs_approval``, ALLOW otherwise; the approval route answers ``approval()``."""

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        if request.url.path.endswith("/approval"):
            return approval()
        if needs_approval(body):
            return httpx.Response(200, json={"verdict": "require_approval", **verdict_extra})
        return httpx.Response(200, json={"verdict": "allow"})

    return respond


def _handler(monkeypatch, respond, path: str, effects, *, async_tool=False, **options):
    hitl = {"poll_interval_ms": 20, **options.pop("hitl", {})}
    if path == "injected":
        client = GovernanceClient(
            api_url="https://core.openbox.ai",
            api_key="obx_test_wait",
            on_api_error=options.get("on_api_error", "fail_open"),
        )
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        options["client"] = client
    else:

        async def asend(self, request, **kwargs):
            return respond(request)

        monkeypatch.setattr(httpx.AsyncClient, "send", asend)
        monkeypatch.setattr(httpx.Client, "send", lambda self, request, **kwargs: respond(request))
        initialize("https://core.example.test", "obx_test_wait", validate=False)
    return OpenBoxLangGraphHandler(
        graph=_graph(effects, async_tool=async_tool),
        options=OpenBoxLangGraphHandlerOptions(hitl=hitl, **options),
    )


async def _run(handler: OpenBoxLangGraphHandler) -> None:
    try:
        await asyncio.wait_for(
            handler.ainvoke(
                {"messages": [HumanMessage(content="send the report")]},
                config={"configurable": {"thread_id": "wait"}},
            ),
            5,
        )
    finally:
        if handler._core_runtime is not None:
            await handler._core_runtime.aclose()


def _is_signal(body: dict[str, Any]) -> bool:
    return body.get("event_type") == "SignalReceived"


def _down() -> httpx.Response:
    return httpx.Response(503, json={"code": 503, "message": "approval service down"})


@pytest.mark.parametrize("path", ["default", "injected"])
@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
async def test_entry_wait_ends_at_the_approvals_expiry_when_polls_fail(
    monkeypatch, caplog, path, on_api_error
):
    effects: list[str] = []
    respond = _core(_is_signal, {"approval_expiration_time": _expires_in(0.3)}, _down)
    handler = _handler(monkeypatch, respond, path, effects, on_api_error=on_api_error)

    started = time.monotonic()
    with caplog.at_level(logging.ERROR), pytest.raises(GovernanceHaltError) as caught:
        await _run(handler)

    assert isinstance(caught.value.__cause__, ApprovalExpiredError)
    assert time.monotonic() - started < 3
    assert effects == []
    assert any(r.levelno == logging.ERROR and FAILED_POLL in r.getMessage() for r in caplog.records)


async def test_hard_cap_ends_a_pending_entry_wait(monkeypatch):
    effects: list[str] = []
    pending = lambda: httpx.Response(200, json={"verdict": "require_approval"})  # noqa: E731
    respond = _core(_is_signal, {"approval_expiration_time": _expires_in(3600)}, pending)
    handler = _handler(monkeypatch, respond, "default", effects, hitl={"max_wait_ms": 200})

    with pytest.raises(GovernanceHaltError) as caught:
        await _run(handler)

    assert isinstance(caught.value.__cause__, ApprovalTimeoutError)
    assert effects == []


@pytest.mark.parametrize("interval_ms", [1, 1000])
async def test_entry_never_accepts_an_allow_after_the_cap(monkeypatch, interval_ms):
    effects: list[str] = []
    polls: list[int] = []

    def late_allow():
        polls.append(1)
        # Even a transport that blocks the loop can return after the timer is due.
        time.sleep(0.08)
        return httpx.Response(200, json={"verdict": "allow"})

    respond = _core(_is_signal, {"approval_expiration_time": _expires_in(3600)}, late_allow)
    handler = _handler(
        monkeypatch, respond, "default", effects,
        hitl={"poll_interval_ms": interval_ms, "max_wait_ms": 40},
    )
    with pytest.raises(GovernanceHaltError) as caught:
        await _run(handler)
    assert isinstance(caught.value.__cause__, ApprovalTimeoutError)
    assert polls == ([1] if interval_ms == 1 else [])
    assert effects == []


@pytest.mark.parametrize("async_tool", [False, True], ids=["sync-tool", "async-tool"])
async def test_tool_never_runs_on_a_late_allow(monkeypatch, async_tool):
    def tool_start(body):
        return (
            body.get("event_type") == "ActivityStarted"
            and body.get("activity_type") == "send_report"
        )

    def late_allow():
        time.sleep(0.08)
        return httpx.Response(200, json={"verdict": "allow"})

    effects: list[str] = []
    respond = _core(tool_start, {"approval_expiration_time": _expires_in(3600)}, late_allow)
    handler = _handler(
        monkeypatch, respond, "default", effects, async_tool=async_tool,
        hitl={"max_wait_ms": 40},
    )
    with pytest.raises(OpenBoxError):
        await _run(handler)
    assert "tool" not in effects


async def test_without_a_core_expiry_the_fallback_ends_the_wait(monkeypatch):
    monkeypatch.setattr("openbox_langgraph.hitl._FALLBACK_MAX_WAIT_S", 0.2)
    effects: list[str] = []
    handler = _handler(monkeypatch, _core(_is_signal, {}, _down), "default", effects)

    with pytest.raises(GovernanceHaltError) as caught:
        await _run(handler)

    assert isinstance(caught.value.__cause__, ApprovalTimeoutError)
    assert effects == []


async def test_a_later_expiry_from_a_poll_moves_the_end_of_the_wait(monkeypatch):
    """A poll reports the approval open until later, then the approval endpoint
    goes down: the wait goes on past the verdict's expiry (a reviewer can still
    decide) and ends, undecided, at the later one."""
    later = _expires_in(0.6)
    polls: list[int] = []

    def approval() -> httpx.Response:
        polls.append(1)
        if len(polls) > 1:
            return _down()
        body = {"verdict": "require_approval", "approval_expiration_time": later}
        return httpx.Response(200, json=body)

    effects: list[str] = []
    respond = _core(_is_signal, {"approval_expiration_time": _expires_in(0.15)}, approval)
    handler = _handler(monkeypatch, respond, "default", effects)

    started = time.monotonic()
    with pytest.raises(GovernanceHaltError) as caught:
        await _run(handler)

    assert isinstance(caught.value.__cause__, ApprovalExpiredError)
    assert 0.45 < time.monotonic() - started < 3
    assert effects == []


@pytest.mark.parametrize("async_tool", [False, True], ids=["sync-tool", "async-tool"])
async def test_tool_wait_ends_at_the_approvals_expiry_when_polls_fail(
    monkeypatch, caplog, async_tool
):
    """The tool's own REQUIRE_APPROVAL (callback-owned, default path): the
    approval endpoint is down, the approval expires, the tool never runs."""

    def is_tool_start(body: dict[str, Any]) -> bool:
        return body.get("activity_type") == "send_report" and body.get(
            "event_type"
        ) == "ActivityStarted" and not body.get("hook_trigger")

    effects: list[str] = []
    respond = _core(is_tool_start, {"approval_expiration_time": _expires_in(0.3)}, _down)
    handler = _handler(
        monkeypatch, respond, "default", effects, async_tool=async_tool,
        on_api_error="fail_closed",
    )

    with caplog.at_level(logging.ERROR), pytest.raises(OpenBoxError):
        await _run(handler)

    assert "tool" not in effects
    assert any(r.levelno == logging.ERROR and FAILED_POLL in r.getMessage() for r in caplog.records)


def _approved_late(expires_at: str, approved_at: float):
    """Core's poll answer: allow once decided, always carrying the approval's
    expiry (Core reports approval_expiration_time with every answer)."""

    def approval() -> httpx.Response:
        verdict = "allow" if time.monotonic() >= approved_at else "require_approval"
        return httpx.Response(
            200, json={"verdict": verdict, "approval_expiration_time": expires_at}
        )

    return approval


# PROD-1246: an allow that arrives together with "expired" is still approved.
# Approved 0.1 s in, the approval expires at 0.4 s, polls every 5 s: the wait
# wakes exactly at the expiry and reads allow plus a past expiry.
@pytest.mark.parametrize("path", ["default", "injected"])
async def test_entry_approval_decided_in_the_last_poll_interval_is_approved(monkeypatch, path):
    expiry = _expires_in(0.4)
    approval = _approved_late(expiry, time.monotonic() + 0.1)
    respond = _core(_is_signal, {"approval_expiration_time": expiry}, approval)
    effects: list[str] = []
    handler = _handler(monkeypatch, respond, path, effects, hitl={"poll_interval_ms": 5000})

    await _run(handler)

    assert effects == ["llm", "tool", "llm"]


@pytest.mark.parametrize("async_tool", [False, True], ids=["sync-tool", "async-tool"])
async def test_tool_approval_decided_in_the_last_poll_interval_is_approved(
    monkeypatch, async_tool
):
    def is_tool_start(body: dict[str, Any]) -> bool:
        return body.get("activity_type") == "send_report" and body.get(
            "event_type"
        ) == "ActivityStarted" and not body.get("hook_trigger")

    expiry = _expires_in(0.4)
    approval = _approved_late(expiry, time.monotonic() + 0.1)
    respond = _core(is_tool_start, {"approval_expiration_time": expiry}, approval)
    effects: list[str] = []
    handler = _handler(
        monkeypatch, respond, "default", effects, async_tool=async_tool,
        hitl={"poll_interval_ms": 5000},
    )

    await _run(handler)

    assert effects == ["llm", "tool", "llm"]


# hitl.enabled=False: a REQUIRE_APPROVAL is rejected at once, nothing is polled
# and the operation never runs (as in the CrewAI and Mastra SDKs).
def _never_polled(polls: list[int]):
    def approval() -> httpx.Response:
        polls.append(1)
        return httpx.Response(200, json={"verdict": "allow"})

    return approval


@pytest.mark.parametrize("path", ["default", "injected"])
async def test_hitl_disabled_rejects_an_entry_approval_without_polling(monkeypatch, path):
    polls: list[int] = []
    respond = _core(
        _is_signal, {"approval_expiration_time": _expires_in(60)}, _never_polled(polls)
    )
    effects: list[str] = []
    handler = _handler(monkeypatch, respond, path, effects, hitl={"enabled": False})

    with pytest.raises(GovernanceHaltError, match="HITL is disabled") as caught:
        await _run(handler)

    assert isinstance(caught.value.__cause__, ApprovalRejectedError)
    assert effects == []
    assert polls == []


@pytest.mark.parametrize("async_tool", [False, True], ids=["sync-tool", "async-tool"])
async def test_hitl_disabled_rejects_a_tool_approval_without_polling(monkeypatch, async_tool):
    def is_tool_start(body: dict[str, Any]) -> bool:
        return body.get("activity_type") == "send_report" and body.get(
            "event_type"
        ) == "ActivityStarted" and not body.get("hook_trigger")

    polls: list[int] = []
    respond = _core(
        is_tool_start, {"approval_expiration_time": _expires_in(60)}, _never_polled(polls)
    )
    effects: list[str] = []
    handler = _handler(
        monkeypatch, respond, "default", effects, async_tool=async_tool,
        hitl={"enabled": False},
    )

    with pytest.raises(OpenBoxError, match="HITL is disabled"):
        await _run(handler)

    assert "tool" not in effects
    assert polls == []
