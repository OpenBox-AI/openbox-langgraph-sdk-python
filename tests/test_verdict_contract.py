"""A 200 from Core without a valid verdict is a contract violation, never an ALLOW.

Both transports read the verdict with the base SDK's exact
``parse_wire_verdict``. Core sends ``verdict`` as one of five lowercase strings,
so anything else in it — null, empty, padded, another case, a v1.0 alias, a
number — and a body that is not a JSON object or not JSON at all is a contract
violation: it blocks under every ``on_api_error`` and is logged at ERROR. The
v1.0 ``action`` field is read only when the ``verdict`` key is absent (a Core
older than 2026-01-23). On the approval route a missing or unknown decision
means the approval is still pending.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Annotated, Any, TypedDict

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from openbox_langgraph.client import ApprovalPollParams, GovernanceClient
from openbox_langgraph.config import initialize
from openbox_langgraph.errors import GovernanceBlockedError
from openbox_langgraph.langgraph_handler import (
    OpenBoxLangGraphHandler,
    OpenBoxLangGraphHandlerOptions,
)
from openbox_langgraph.types import LangChainGovernanceEvent, Verdict

INVALID_200_BODIES = {
    "empty-object": b"{}",
    "null-verdict": b'{"verdict": null}',
    "null-verdict-legacy-action": b'{"verdict": null, "action": "continue"}',
    "empty-verdict": b'{"verdict": ""}',
    "unknown-verdict": b'{"verdict": "blocked"}',
    "unknown-action": b'{"action": "proceed"}',
    "numeric-verdict": b'{"verdict": 3}',
    "wrong-key-case": b'{"Verdict": "allow"}',
    "list-body": b'[{"verdict": "allow"}]',
    "string-body": b'"allow"',
    "not-json": b"<html>ok</html>",
}
# Close to a verdict but not one Core sends: each is a malformed body that
# blocks — none may parse, least of all to ALLOW.
NOT_EXACT = ["BLOCK", "Allow", "Require-Approval", "request_approval", "stop", "continue",
             " block ", "Halt\n", "allow "]
EXACT = {
    ("verdict", "allow"): Verdict.ALLOW,
    ("verdict", "constrain"): Verdict.CONSTRAIN,
    ("verdict", "require_approval"): Verdict.REQUIRE_APPROVAL,
    ("verdict", "block"): Verdict.BLOCK,
    ("verdict", "halt"): Verdict.HALT,
    # v1.0: only when the verdict key is absent
    ("action", "continue"): Verdict.ALLOW,
    ("action", "stop"): Verdict.HALT,
    ("action", "require-approval"): Verdict.REQUIRE_APPROVAL,
}


def _event(activity_id: str = "act-1") -> LangChainGovernanceEvent:
    return LangChainGovernanceEvent(
        source="workflow-telemetry",
        event_type="ToolStarted",
        workflow_id="wf-1",
        run_id="run-1",
        workflow_type="Agent",
        task_queue="langgraph",
        timestamp="2026-12-09T00:00:00Z",
        activity_id=activity_id,
        activity_type="tool_call",
    )


def _client(content: bytes, on_api_error: str = "fail_open") -> GovernanceClient:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=content)

    client = GovernanceClient(
        api_url="https://core.openbox.ai", api_key="obx_test_abc", on_api_error=on_api_error
    )
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    client._sync_client = httpx.Client(transport=httpx.MockTransport(respond))
    return client


def _violation_logged(caplog) -> bool:
    return any(
        r.levelno == logging.ERROR and "no valid verdict" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
@pytest.mark.parametrize("content", INVALID_200_BODIES.values(), ids=INVALID_200_BODIES.keys())
async def test_invalid_200_blocks_on_the_own_transport(content, on_api_error, caplog):
    client = _client(content, on_api_error)

    with caplog.at_level(logging.ERROR):
        for _ in range(2):  # a resend is evaluated again, never deduplicated to ALLOW
            with pytest.raises(GovernanceBlockedError):
                await client.evaluate_event(_event())
        with pytest.raises(GovernanceBlockedError):
            client.evaluate_event_sync(_event("act-2"))
        with pytest.raises(GovernanceBlockedError):
            await client.evaluate_raw({"event_type": "ActivityStarted"})
    await client.close()

    assert _violation_logged(caplog)


@pytest.mark.parametrize("field_value,expected", EXACT.items(), ids=[f"{k}={v}" for k, v in EXACT])
async def test_valid_verdicts_parse_exactly(field_value, expected):
    field, value = field_value
    client = _client(json.dumps({field: value}).encode())

    result = await client.evaluate_event(_event())
    await client.close()

    assert result is not None and result.verdict == expected


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
@pytest.mark.parametrize("raw", NOT_EXACT)
async def test_non_exact_verdict_blocks_on_the_own_transport(raw, on_api_error, caplog):
    client = _client(json.dumps({"verdict": raw}).encode(), on_api_error)

    with caplog.at_level(logging.ERROR), pytest.raises(GovernanceBlockedError):
        await client.evaluate_event(_event())
    await client.close()

    assert _violation_logged(caplog)


@pytest.mark.parametrize("raw", NOT_EXACT)
async def test_non_exact_verdict_blocks_on_the_default_path(monkeypatch, raw):
    """Through the base SDK's client the same body is a malformed response:
    the prompt's SignalReceived blocks and the graph never runs."""
    body = json.dumps({"verdict": raw}).encode()

    async def asend(self, request, **kwargs):
        return httpx.Response(200, content=body)

    monkeypatch.setattr(httpx.AsyncClient, "send", asend)
    monkeypatch.setattr(
        httpx.Client, "send", lambda self, request, **kwargs: httpx.Response(200, content=body)
    )
    initialize("https://core.example.test", "obx_test_contract", validate=False)
    effects: list[str] = []
    governed = OpenBoxLangGraphHandler(graph=_graph(effects))
    try:
        with pytest.raises(GovernanceBlockedError):
            await asyncio.wait_for(
                governed.ainvoke(
                    {"messages": [HumanMessage(content="hi")]},
                    config={"configurable": {"thread_id": "contract"}},
                ),
                5,
            )
    finally:
        await governed._core_runtime.aclose()

    assert effects == []


@pytest.mark.parametrize(
    "content",
    [b"{}", b'{"verdict": "maybe"}', b'{"action": ""}', b"not json", b"[]"],
    ids=["empty", "unknown", "empty-action", "not-json", "list"],
)
async def test_approval_without_a_decision_is_still_pending(content):
    client = _client(content)

    response = await client.poll_approval(ApprovalPollParams("wf-1", "run-1", "act-1"))
    await client.close()

    assert response is None or response.verdict == Verdict.REQUIRE_APPROVAL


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


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
@pytest.mark.parametrize("content", INVALID_200_BODIES.values(), ids=INVALID_200_BODIES.keys())
async def test_invalid_200_blocks_on_the_default_path(monkeypatch, caplog, content, on_api_error):
    """Through the base SDK's client: the prompt's SignalReceived gets an invalid
    200, and the turn stops before the graph runs."""

    async def asend(self, request, **kwargs):
        return httpx.Response(200, content=content)

    monkeypatch.setattr(httpx.AsyncClient, "send", asend)
    monkeypatch.setattr(
        httpx.Client, "send", lambda self, request, **kwargs: httpx.Response(200, content=content)
    )
    initialize("https://core.example.test", "obx_test_contract", validate=False)
    effects: list[str] = []
    governed = OpenBoxLangGraphHandler(
        graph=_graph(effects), options=OpenBoxLangGraphHandlerOptions(on_api_error=on_api_error)
    )
    try:
        with caplog.at_level(logging.ERROR), pytest.raises(Exception) as caught:
            await asyncio.wait_for(
                governed.ainvoke(
                    {"messages": [HumanMessage(content="hi")]},
                    config={"configurable": {"thread_id": "contract"}},
                ),
                5,
            )
    finally:
        await governed._core_runtime.aclose()

    assert effects == []
    # A non-object body crashes the base parser itself; that error is raised
    # as-is (fail closed). Every other shape is this SDK's block.
    if content not in (INVALID_200_BODIES["list-body"], INVALID_200_BODIES["string-body"]):
        assert isinstance(caught.value, GovernanceBlockedError)
    assert any(r.levelno == logging.ERROR and "action blocked" in r.getMessage()
               for r in caplog.records)
    assert not any("action allowed" in r.getMessage() for r in caplog.records)
