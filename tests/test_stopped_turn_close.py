"""The best-effort close of a turn stopped before its graph ran.

It is a WorkflowFailed: Core records the session as failed/blocked/halted only
on WorkflowFailed, and shows a WorkflowCompleted as completed. Core decodes its
``error`` as ErrorInfo (``{type, message}``); a bare string is rejected with
HTTP 400. And because the turn already stopped, a
close Core cannot take lets no action run: it must never raise the
"action allowed without policy evaluation (fail_open)" alarm.
"""

from __future__ import annotations

import json
import logging
from typing import Annotated, Any, TypedDict

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from openbox_langgraph.client import GovernanceClient
from openbox_langgraph.config import initialize
from openbox_langgraph.errors import GovernanceBlockedError
from openbox_langgraph.langgraph_handler import (
    OpenBoxLangGraphHandler,
    OpenBoxLangGraphHandlerOptions,
)


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _graph(effects: list[str]) -> Any:
    def agent(state):
        effects.append("llm")
        return {"messages": [AIMessage(content="done")]}

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", END)
    return graph.compile()


def _core(close_status: int):
    """BLOCK the prompt pre-screen; answer the close with ``close_status``."""
    sent: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        sent.append(body)
        if body.get("event_type") == "WorkflowFailed":
            if close_status == 200:
                return httpx.Response(200, json={"verdict": "allow"})
            return httpx.Response(close_status, json={"code": close_status, "message": "rejected"})
        if str(body.get("activity_id", "")).endswith("-pre"):
            return httpx.Response(200, json={"verdict": "block", "reason": "bad prompt"})
        return httpx.Response(200, json={"verdict": "allow"})

    return respond, sent


async def _stop_a_turn(handler: OpenBoxLangGraphHandler, caplog) -> None:
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(GovernanceBlockedError, match="bad prompt"),
    ):
        await handler.ainvoke(
            {"messages": [HumanMessage(content="send the report")]},
            config={"configurable": {"thread_id": "close"}},
        )


def _default_handler(monkeypatch, respond, effects) -> OpenBoxLangGraphHandler:
    async def asend(self, request, **kwargs):
        return respond(request)

    monkeypatch.setattr(httpx.AsyncClient, "send", asend)
    monkeypatch.setattr(httpx.Client, "send", lambda self, request, **kwargs: respond(request))
    initialize("https://core.example.test", "obx_test_close", validate=False)
    return OpenBoxLangGraphHandler(graph=_graph(effects))


def _injected_handler(respond, effects) -> OpenBoxLangGraphHandler:
    client = GovernanceClient(api_url="https://core.openbox.ai", api_key="obx_test_close")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    return OpenBoxLangGraphHandler(
        graph=_graph(effects), options=OpenBoxLangGraphHandlerOptions(client=client)
    )


@pytest.mark.parametrize("path", ["default", "injected"])
async def test_close_sends_error_as_error_info(monkeypatch, caplog, path):
    respond, sent = _core(200)
    effects: list[str] = []
    if path == "default":
        handler = _default_handler(monkeypatch, respond, effects)
    else:
        handler = _injected_handler(respond, effects)
    try:
        await _stop_a_turn(handler, caplog)
    finally:
        if handler._core_runtime is not None:
            await handler._core_runtime.aclose()

    assert effects == []
    closes = [b for b in sent if b.get("event_type") in ("WorkflowCompleted", "WorkflowFailed")]
    assert [b["event_type"] for b in closes] == ["WorkflowFailed"]
    assert closes[0]["status"] == "failed"
    error = closes[0]["error"]
    assert error["type"] == "GovernanceBlockedError"
    assert "bad prompt" in error["message"]


@pytest.mark.parametrize("close_status", [400, 503])
@pytest.mark.parametrize("path", ["default", "injected"])
async def test_failed_close_never_raises_the_fail_open_alarm(
    monkeypatch, caplog, path, close_status
):
    respond, sent = _core(close_status)
    effects: list[str] = []
    if path == "default":
        handler = _default_handler(monkeypatch, respond, effects)
    else:
        handler = _injected_handler(respond, effects)
    try:
        await _stop_a_turn(handler, caplog)
    finally:
        if handler._core_runtime is not None:
            await handler._core_runtime.aclose()

    assert effects == []
    assert any(b.get("event_type") == "WorkflowFailed" for b in sent)
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert not [m for m in errors if "OpenBox governance unavailable" in m], errors
    assert any(
        r.levelno == logging.WARNING and "telemetry not delivered" in r.getMessage()
        for r in caplog.records
    )
