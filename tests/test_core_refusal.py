"""A deliberate refusal from Core always blocks, whatever ``on_api_error`` says.

Refusal = HTTP 401/402/403, or any body with ``refusal: true``. It is never
retried, never downgraded to a fail-open ALLOW, and surfaces as
``GovernanceBlockedError`` carrying Core's message, ``refusal_reason``, status
and ``upgrade_url``.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from openbox_core.client import EvaluationClient
from openbox_core.errors import GovernanceBlockedError as CoreGovernanceBlockedError

from openbox_langgraph.client import ApprovalPollParams, GovernanceClient
from openbox_langgraph.config import initialize
from openbox_langgraph.errors import GovernanceBlockedError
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
        (503, {"json": {"code": 503, "message": "nope", "refusal": 1}}),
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


async def test_base_sdk_refusal_is_never_laundered_into_fail_open(monkeypatch):
    """The default handler evaluates through the base SDK. A refusal error raised
    there reaches the caller as this SDK's blocked error, even under fail_open."""

    async def refuse(client, payload):
        error = CoreGovernanceBlockedError("block", "evaluation limit reached")
        error.refusal_reason = "EVALUATION_CAP_REACHED"
        error.status_code = 402
        raise error

    def no_network(*args, **kwargs):
        raise AssertionError("Unexpected network request")

    monkeypatch.setattr(EvaluationClient, "aevaluate", refuse)
    monkeypatch.setattr(httpx.AsyncClient, "send", no_network)
    initialize("https://core.example.test", "obx_test_refusal", validate=False)
    effects: list[str] = []
    governed = OpenBoxLangGraphHandler(graph=_graph(effects))
    try:
        with pytest.raises(GovernanceBlockedError) as caught:
            await _run(governed)
    finally:
        await governed._core_runtime.aclose()

    assert effects == []
    assert caught.value.refusal_reason == "EVALUATION_CAP_REACHED"
    assert caught.value.status_code == 402
