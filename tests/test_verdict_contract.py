"""A 200 from Core without a valid verdict is a contract violation, never an ALLOW.

No body object, no verdict, a null, empty, non-string or unknown one, or a body
that is not JSON: each blocks under every ``on_api_error`` and is logged at
ERROR — on this client's own transport, and for the events this SDK sends
through the base SDK on the default handler path. Both read the verdict with
the base SDK's strict ``parse_wire_verdict`` (which, like Core's v1.0 contract,
takes ``action`` when ``verdict`` is absent). A padded stop verdict
(``" block "``) is a BLOCK, never the loose parser's ALLOW. On the approval
route a missing or unknown decision means the approval is still pending.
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

from openbox_langgraph.client import ApprovalPollParams, GovernanceClient
from openbox_langgraph.config import initialize
from openbox_langgraph.errors import GovernanceBlockedError, GovernanceHaltError
from openbox_langgraph.langgraph_handler import (
    OpenBoxLangGraphHandler,
    OpenBoxLangGraphHandlerOptions,
)
from openbox_langgraph.types import LangChainGovernanceEvent, Verdict

INVALID_200_BODIES = {
    "empty-object": b"{}",
    "null-verdict": b'{"verdict": null}',
    "empty-verdict": b'{"verdict": ""}',
    "unknown-verdict": b'{"verdict": "blocked"}',
    "unknown-action": b'{"action": "proceed"}',
    "numeric-verdict": b'{"verdict": 3}',
    "wrong-key-case": b'{"Verdict": "allow"}',
    "list-body": b'[{"verdict": "allow"}]',
    "string-body": b'"allow"',
    "not-json": b"<html>ok</html>",
}
VALID = {
    "BLOCK": Verdict.BLOCK,
    "Require-Approval": Verdict.REQUIRE_APPROVAL,
    "request_approval": Verdict.REQUIRE_APPROVAL,
    "stop": Verdict.HALT,
    "continue": Verdict.ALLOW,
    "constrain": Verdict.CONSTRAIN,
    " block ": Verdict.BLOCK,
    "Halt\n": Verdict.HALT,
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


@pytest.mark.parametrize("raw,expected", VALID.items(), ids=VALID.keys())
async def test_valid_verdicts_parse_exactly(raw, expected):
    client = _client(json.dumps({"verdict": raw}).encode())

    result = await client.evaluate_event(_event())
    await client.close()

    assert result is not None and result.verdict == expected


@pytest.mark.parametrize("raw", [" block ", "Block ", " halt"])
async def test_padded_stop_verdict_on_the_default_path_is_never_allow(monkeypatch, raw):
    """The base SDK's loose parser reads a padded verdict as ALLOW; for every
    event this SDK sends, the strict reading of the body wins."""
    body = json.dumps({"verdict": raw, "reason": "padded"}).encode()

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
        with pytest.raises((GovernanceBlockedError, GovernanceHaltError), match="padded"):
            await governed.ainvoke(
                {"messages": [HumanMessage(content="hi")]},
                config={"configurable": {"thread_id": "contract"}},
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
            await governed.ainvoke(
                {"messages": [HumanMessage(content="hi")]},
                config={"configurable": {"thread_id": "contract"}},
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
