"""A deliberate refusal from Core always blocks, whatever ``on_api_error`` says.

Refusal = HTTP 401/402/403, or any body with ``refusal: true`` (the boolean, or
the string "true", exactly as the base SDK reads it). It is never retried,
never downgraded to a fail-open ALLOW, and surfaces as ``GovernanceBlockedError``
carrying Core's message, ``refusal_reason``, status and ``upgrade_url`` — on
this client's own transport and on the default handler path through the base
SDK alike. A 401/403 refusal is also still an ``OpenBoxAuthError``.
"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any, TypedDict

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from openbox_core.client import EvaluationClient
from openbox_core.errors import GovernanceAPIError as CoreGovernanceAPIError

from openbox_langgraph.client import ApprovalPollParams, GovernanceClient
from openbox_langgraph.config import initialize
from openbox_langgraph.errors import GovernanceBlockedError, OpenBoxAuthError, OpenBoxNetworkError
from openbox_langgraph.langgraph_handler import (
    OpenBoxLangGraphHandler,
    OpenBoxLangGraphHandlerOptions,
)
from openbox_langgraph.types import LangChainGovernanceEvent

QUOTA_BODY = {
    "code": 402,
    "message": "evaluation limit reached (1000/1000 this month).",
    "refusal": True,
    "refusal_reason": "EVALUATION_CAP_REACHED",
    "error": "quota_exceeded",
    "current": 1000,
    "limit": 1000,
    "upgrade_url": "https://platform.openbox.ai/billing",
}


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _event() -> LangChainGovernanceEvent:
    return LangChainGovernanceEvent(
        source="workflow-telemetry",
        event_type="ToolStarted",
        workflow_id="wf-1",
        run_id="run-1",
        workflow_type="Agent",
        task_queue="langgraph",
        timestamp="2026-12-08T00:00:00Z",
        activity_id="act-1",
        activity_type="tool_call",
    )


def _responder(status: int, **kwargs: Any):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, **kwargs)

    return handler, requests


def _client(handler, on_api_error: str = "fail_open") -> GovernanceClient:
    client = GovernanceClient(
        api_url="https://core.openbox.ai", api_key="obx_test_abc", on_api_error=on_api_error
    )
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client._sync_client = httpx.Client(transport=httpx.MockTransport(handler))
    return client


def _graph(effects: list[str]) -> Any:
    @tool
    def send_report(to: str) -> str:
        """Send the report."""
        effects.append("tool")
        return "sent"

    def agent(state):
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


async def _run(handler: OpenBoxLangGraphHandler) -> None:
    await handler.ainvoke(
        {"messages": [HumanMessage(content="send the report")]},
        config={"configurable": {"thread_id": "refusal"}},
    )


class _InterruptedBody(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __iter__(self):
        yield b"{"
        raise httpx.ReadTimeout("body interrupted")

    async def __aiter__(self):
        for chunk in self:
            yield chunk


@pytest.mark.parametrize("status", [401, 402, 403])
async def test_interrupted_refusal_blocks_once_on_both_transports(status):
    handler_fn, requests = _responder(status, stream=_InterruptedBody())
    client = _client(handler_fn)
    try:
        with pytest.raises(GovernanceBlockedError) as asynchronous:
            await client.evaluate_event(_event())
        with pytest.raises(GovernanceBlockedError) as synchronous:
            client.evaluate_event_sync(_event())
    finally:
        await client.close()
    assert asynchronous.value.status_code == synchronous.value.status_code == status
    assert len(requests) == 2


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
async def test_quota_refusal_blocks_the_run_and_the_tool_never_runs(on_api_error):
    handler_fn, requests = _responder(402, json=QUOTA_BODY)
    client = _client(handler_fn, on_api_error)
    effects: list[str] = []
    governed = OpenBoxLangGraphHandler(
        graph=_graph(effects), options=OpenBoxLangGraphHandlerOptions(client=client)
    )

    with pytest.raises(GovernanceBlockedError) as caught:
        await _run(governed)
    await client.close()

    assert effects == []
    assert len(requests) == 1, "a refusal must not be retried"
    error = caught.value
    assert error.refusal_reason == "EVALUATION_CAP_REACHED"
    assert error.status_code == 402
    assert error.upgrade_url == "https://platform.openbox.ai/billing"
    assert "evaluation limit reached" in str(error)
    assert "https://platform.openbox.ai/billing" in str(error)


@pytest.mark.parametrize(
    "status,kwargs",
    [
        (401, {"json": {"code": 401, "message": "invalid token", "refusal": True,
                        "refusal_reason": "AUTH_REJECTED"}}),
        (401, {"content": b"<html>gateway</html>"}),
        (402, {"content": b""}),
        (403, {"json": {"code": 403, "message": "forbidden"}}),
        (400, {"json": {"code": 400, "message": "nope", "refusal": "true"}}),
        (503, {"json": {"code": 503, "message": "nope", "refusal": True}}),
    ],
    ids=["401-body", "401-not-json", "402-no-body", "403-old-body", "400-refusal", "503-refusal"],
)
@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
async def test_every_refusal_shape_blocks(status, kwargs, on_api_error):
    handler_fn, requests = _responder(status, **kwargs)
    client = _client(handler_fn, on_api_error)

    with pytest.raises(GovernanceBlockedError) as caught:
        await client.evaluate_event(_event())
    with pytest.raises(GovernanceBlockedError):
        client.evaluate_event_sync(_event())
    await client.close()

    assert caught.value.status_code == status
    assert len(requests) == 2  # one per call, never retried


async def test_refusal_ends_an_approval_wait_instead_of_polling_forever():
    handler_fn, _ = _responder(402, json=QUOTA_BODY)
    client = _client(handler_fn)

    with pytest.raises(GovernanceBlockedError):
        await client.poll_approval(ApprovalPollParams("wf-1", "run-1", "act-1"))
    with pytest.raises(GovernanceBlockedError):
        await client.evaluate_raw({"event_type": "ActivityStarted"})
    await client.close()


@pytest.mark.parametrize("flag", [1, "1", "yes", "True!"])
@pytest.mark.parametrize("status", [400, 503])
async def test_refusal_flag_must_be_true_like_the_base_sdk(status, flag):
    """Only ``refusal: true`` marks a refusal, as in the base SDK: anything else
    is an ordinary request error (400) or outage (503) that follows on_api_error."""
    handler_fn, requests = _responder(status, json={"code": status, "refusal": flag})
    client = _client(handler_fn)

    assert await client.evaluate_event(_event()) is None  # fail_open, not a block
    await client.close()

    assert len(requests) == (1 if status == 400 else 3)


async def test_401_and_403_refusals_are_still_auth_errors():
    for status in (401, 403):
        handler_fn, _ = _responder(status, json={"code": status, "refusal": True})
        client = _client(handler_fn)
        with pytest.raises(GovernanceBlockedError) as caught:
            await client.evaluate_event(_event())
        await client.close()
        assert isinstance(caught.value, OpenBoxAuthError)
        assert caught.value.status_code == status


def _core_on_the_wire(monkeypatch, decide) -> list[tuple[str, dict[str, Any]]]:
    """Route every httpx request (the base SDK's included) to ``decide``."""
    import json

    sent: list[tuple[str, dict[str, Any]]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        sent.append((request.url.path, body))
        return decide(request.url.path, body)

    async def asend(self, request, **kwargs):
        return respond(request)

    monkeypatch.setattr(httpx.AsyncClient, "send", asend)
    monkeypatch.setattr(httpx.Client, "send", lambda self, request, **kwargs: respond(request))
    initialize("https://core.example.test", "obx_test_refusal", validate=False)
    return sent


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
async def test_base_sdk_refusal_is_never_laundered_into_fail_open(monkeypatch, on_api_error):
    """The default handler evaluates through the base SDK. A real 402 from Core
    blocks the turn before the graph runs, as this SDK's error, once."""
    sent = _core_on_the_wire(monkeypatch, lambda path, body: httpx.Response(402, json=QUOTA_BODY))
    effects: list[str] = []
    governed = OpenBoxLangGraphHandler(
        graph=_graph(effects), options=OpenBoxLangGraphHandlerOptions(on_api_error=on_api_error)
    )
    try:
        with pytest.raises(GovernanceBlockedError) as caught:
            await _run(governed)
    finally:
        await governed._core_runtime.aclose()

    assert effects == []
    assert [body["event_type"] for _, body in sent] == ["SignalReceived"], "never retried"
    assert caught.value.refusal_reason == "EVALUATION_CAP_REACHED"
    assert caught.value.status_code == 402
    assert caught.value.upgrade_url == "https://platform.openbox.ai/billing"


async def test_default_path_tool_refusal_blocks_the_tool(monkeypatch):
    """A 402 on the tool's own ActivityStarted, mid-turn, on the default path:
    the tool never runs and the caller gets this SDK's blocked error."""

    def decide(path: str, body: dict[str, Any]) -> httpx.Response:
        if body.get("activity_type") == "send_report" and not body.get("hook_trigger"):
            return httpx.Response(402, json=QUOTA_BODY)
        return httpx.Response(200, json={"verdict": "allow"})

    _core_on_the_wire(monkeypatch, decide)
    effects: list[str] = []
    governed = OpenBoxLangGraphHandler(graph=_graph(effects))
    try:
        with pytest.raises(GovernanceBlockedError) as caught:
            await _run(governed)
    finally:
        await governed._core_runtime.aclose()

    assert "tool" not in effects
    assert caught.value.refusal_reason == "EVALUATION_CAP_REACHED"


async def test_default_path_approval_poll_refusal_ends_the_wait(monkeypatch):
    """REQUIRE_APPROVAL on the prompt, then a 402 on the approval poll: the wait
    ends at once as this SDK's blocked error with Core's refusal fields."""

    def decide(path: str, body: dict[str, Any]) -> httpx.Response:
        if path.endswith("/approval"):
            return httpx.Response(402, json=QUOTA_BODY)
        if body.get("event_type") == "SignalReceived":
            return httpx.Response(200, json={"verdict": "require_approval"})
        return httpx.Response(200, json={"verdict": "allow"})

    _core_on_the_wire(monkeypatch, decide)
    effects: list[str] = []
    governed = OpenBoxLangGraphHandler(graph=_graph(effects))
    governed._config.hitl.poll_interval_ms = 5
    try:
        with pytest.raises(GovernanceBlockedError) as caught:
            await asyncio.wait_for(_run(governed), 2)
    finally:
        await governed._core_runtime.aclose()

    assert effects == []
    assert caught.value.refusal_reason == "EVALUATION_CAP_REACHED"
    assert caught.value.status_code == 402


async def test_validate_api_key_translates_every_base_error(monkeypatch):
    async def fail(client):
        raise CoreGovernanceAPIError("core unreachable")

    monkeypatch.setattr(EvaluationClient, "avalidate_api_key", fail)
    core_client = EvaluationClient("https://core.example.test", "obx_test_refusal")
    client = GovernanceClient(
        api_url="https://core.example.test", api_key="obx_test_refusal", core_client=core_client
    )
    with pytest.raises(OpenBoxNetworkError):
        await client.validate_api_key()
    await core_client.aclose()
