"""A consumer-governed tool start is enforced before the tool body runs.

Handlers with no activity bridge (an injected client, a subagent-gated handler)
govern ToolStarted from the ``astream_events`` consumer, which used to run
behind the graph: a tool pending approval, or refused by Core, had already run
when its verdict arrived. ``ToolStartGate`` now holds the body until the
consumer has enforced the start, for sync and async tools alike.
"""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any, TypedDict

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from openbox_langgraph.client import GovernanceClient
from openbox_langgraph.errors import GovernanceBlockedError
from openbox_langgraph.langgraph_handler import (
    OpenBoxLangGraphHandler,
    OpenBoxLangGraphHandlerOptions,
)

QUOTA_BODY = {
    "code": 402,
    "message": "evaluation limit reached",
    "refusal": True,
    "refusal_reason": "EVALUATION_CAP_REACHED",
}


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _graph(effects: list[str], *, async_tool: bool) -> Any:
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


def _handler(tool_answer: httpx.Response, effects: list[str], *, async_tool: bool):
    """Injected client: Core answers the tool's ActivityStarted with ``tool_answer``,
    keeps every approval pending, and allows everything else."""
    polls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        if request.url.path.endswith("/approval"):
            polls.append(body["activity_id"])
            return httpx.Response(200, json={"verdict": "require_approval"})
        tool_start = body.get("event_type") == "ActivityStarted"
        if tool_start and body.get("activity_type") == "send_report":
            return httpx.Response(tool_answer.status_code, content=tool_answer.content)
        return httpx.Response(200, json={"verdict": "allow"})

    client = GovernanceClient(api_url="https://core.openbox.ai", api_key="obx_test_gate")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    handler = OpenBoxLangGraphHandler(
        graph=_graph(effects, async_tool=async_tool),
        options=OpenBoxLangGraphHandlerOptions(client=client),
    )
    handler._config.hitl.poll_interval_ms = 5
    return handler, polls


async def _run(handler: OpenBoxLangGraphHandler) -> None:
    await handler.ainvoke(
        {"messages": [HumanMessage(content="send the report")]},
        config={"configurable": {"thread_id": "gate"}},
    )


@pytest.mark.parametrize("async_tool", [False, True], ids=["sync-tool", "async-tool"])
async def test_pending_tool_start_runs_no_tool(async_tool):
    effects: list[str] = []
    answer = httpx.Response(200, json={"verdict": "require_approval", "reason": "review"})
    handler, polls = _handler(answer, effects, async_tool=async_tool)
    task = asyncio.create_task(_run(handler))
    try:
        for _ in range(200):
            if polls:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)  # many poll intervals: the tool must still be parked
        assert polls, "the tool start never asked for approval"
        assert not task.done()
        assert effects == ["llm"]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    await asyncio.sleep(0.05)
    assert "tool" not in effects, "a cancelled turn released its held tool"


@pytest.mark.parametrize("async_tool", [False, True], ids=["sync-tool", "async-tool"])
async def test_refused_tool_start_runs_no_tool(async_tool):
    effects: list[str] = []
    handler, _ = _handler(httpx.Response(402, json=QUOTA_BODY), effects, async_tool=async_tool)

    with pytest.raises(GovernanceBlockedError) as caught:
        await asyncio.wait_for(_run(handler), 5)
    await asyncio.sleep(0.05)

    assert effects == ["llm"]
    assert caught.value.refusal_reason == "EVALUATION_CAP_REACHED"


@pytest.mark.parametrize("async_tool", [False, True], ids=["sync-tool", "async-tool"])
async def test_allowed_tool_start_runs_the_tool_once(async_tool):
    effects: list[str] = []
    allow = httpx.Response(200, json={"verdict": "allow"})
    handler, _ = _handler(allow, effects, async_tool=async_tool)

    await asyncio.wait_for(_run(handler), 5)

    assert effects == ["llm", "tool", "llm"]
