"""Entry verdicts (SignalReceived, WorkflowStarted) are enforced before the graph runs.

Regression: ``_pre_screen_input`` sent the user-prompt SignalReceived and the
WorkflowStarted event and discarded both verdicts. With a REQUIRE_APPROVAL rule
on SignalReceived, Core opened a pending approval while the graph kept calling
the model, running tools and writing files; a rejection stopped nothing.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import Annotated, Any, TypedDict

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from openbox_core.client import EvaluationClient
from openbox_core.contracts.results import ApprovalResult, EvaluationResult, Verdict
from openbox_core.errors import OpenBoxAuthError as CoreOpenBoxAuthError

from openbox_langgraph.config import initialize
from openbox_langgraph.errors import (
    GovernanceBlockedError,
    GovernanceHaltError,
    OpenBoxAuthError,
)
from openbox_langgraph.langgraph_handler import (
    OpenBoxLangGraphHandler,
    OpenBoxLangGraphHandlerOptions,
)

ENTRYPOINTS = ["ainvoke", "astream_governed", "astream_events"]


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


class Core:
    """Core stand-in: per-event-type verdicts, scripted approval decisions."""

    def __init__(self, verdicts: dict[str, EvaluationResult]) -> None:
        self.verdicts = verdicts
        self.sent: list[dict[str, Any]] = []
        self.polls: list[str] = []
        self.decision: ApprovalResult | Exception = ApprovalResult()  # pending
        self.polled = asyncio.Event()

    def evaluate(self, payload: dict[str, Any]) -> EvaluationResult:
        self.sent.append(payload)
        key = payload.get("activity_type") if payload.get("activity_type") == "write_note" else None
        return self.verdicts.get(
            key or payload["event_type"], EvaluationResult(verdict=Verdict.ALLOW)
        )

    def poll(self, activity_id: str) -> ApprovalResult:
        self.polls.append(activity_id)
        self.polled.set()
        if isinstance(self.decision, Exception):
            raise self.decision
        return self.decision

    def types(self) -> list[str]:
        return [p["event_type"] for p in self.sent]


@pytest.fixture
async def governed(monkeypatch, tmp_path):
    handlers: list[OpenBoxLangGraphHandler] = []

    def build(verdicts: dict[str, EvaluationResult], **options: Any):
        core = Core(verdicts)
        effects: list[str] = []
        note = tmp_path / "note.txt"

        @tool
        def write_note(text: str) -> str:
            """Write a note to disk."""
            effects.append("tool")
            note.write_text(text)
            return "written"

        model = FakeMessagesListChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "write_note", "args": {"text": "hi"}, "id": "call-1"}],
                ),
                AIMessage(content="done"),
            ]
        )

        async def agent(state):
            effects.append("llm")
            return {"messages": [await model.ainvoke(state["messages"])]}

        graph = StateGraph(State)
        graph.add_node("agent", agent)
        graph.add_node("tools", ToolNode([write_note], handle_tool_errors=True))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges(
            "agent", lambda s: "tools" if s["messages"][-1].tool_calls else END
        )
        graph.add_edge("tools", "agent")

        async def aevaluate(client, payload):
            return core.evaluate(payload)

        async def apoll(client, workflow_id, run_id, activity_id):
            return core.poll(activity_id)

        def no_network(*args, **kwargs):
            raise AssertionError("Unexpected network request")

        monkeypatch.setattr(EvaluationClient, "evaluate", lambda c, p: core.evaluate(p))
        monkeypatch.setattr(EvaluationClient, "aevaluate", aevaluate)
        monkeypatch.setattr(EvaluationClient, "apoll_approval", apoll)
        monkeypatch.setattr(httpx.Client, "send", no_network)
        monkeypatch.setattr(httpx.AsyncClient, "send", no_network)
        initialize("https://core.example.test", "obx_test_entry_approval", validate=False)
        handler = OpenBoxLangGraphHandler(
            graph=graph.compile(), options=OpenBoxLangGraphHandlerOptions(**options)
        )
        handler._config.hitl.poll_interval_ms = 5
        handlers.append(handler)
        return handler, core, effects, note

    yield build
    for handler in handlers:
        await handler._core_runtime.aclose()


async def run(handler: OpenBoxLangGraphHandler, entrypoint: str = "ainvoke") -> None:
    inputs = {"messages": [HumanMessage(content="write a note")]}
    config = {"configurable": {"thread_id": "entry-approval"}}
    if entrypoint == "ainvoke":
        await handler.ainvoke(inputs, config=config)
        return
    async for _ in getattr(handler, entrypoint)(inputs, config=config):
        pass


def _approval_on(event_type: str) -> dict[str, EvaluationResult]:
    return {event_type: EvaluationResult(verdict=Verdict.REQUIRE_APPROVAL, reason="needs review")}


async def _pending(core: Core, task: asyncio.Task[None]) -> None:
    await asyncio.wait_for(core.polled.wait(), 2)
    await asyncio.sleep(0.05)  # several poll intervals: the graph must still be parked
    assert not task.done()


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
async def test_pending_signal_approval_runs_nothing(governed, entrypoint):
    handler, core, effects, note = governed(_approval_on("SignalReceived"))
    task = asyncio.create_task(run(handler, entrypoint))
    try:
        await _pending(core, task)
        assert effects == []
        assert not note.exists()
        assert core.types() == ["SignalReceived"]
        assert set(core.polls) == {core.sent[0]["activity_id"]}
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
async def test_approved_signal_resumes_the_same_run_once(governed, entrypoint):
    handler, core, effects, note = governed(_approval_on("SignalReceived"))
    task = asyncio.create_task(run(handler, entrypoint))
    await _pending(core, task)
    core.decision = ApprovalResult(verdict=Verdict.ALLOW)
    await asyncio.wait_for(task, 2)

    assert effects == ["llm", "tool", "llm"]
    assert note.read_text() == "hi"
    counts = Counter(core.types())
    assert counts["SignalReceived"] == 1, "the approved prompt was re-sent"
    assert counts["WorkflowStarted"] == 1
    signal = core.sent[0]
    assert set(core.polls) == {signal["activity_id"]}, "a second approval was requested"
    # Every later event belongs to the run the approval was granted on.
    assert {(p["workflow_id"], p["run_id"]) for p in core.sent} == {
        (signal["workflow_id"], signal["run_id"])
    }


@pytest.mark.parametrize(
    "decision",
    [
        ApprovalResult(verdict=Verdict.BLOCK, reason="rejected by reviewer"),
        ApprovalResult(verdict=Verdict.HALT, reason="rejected by reviewer"),
        ApprovalResult(expired=True),
    ],
    ids=["reject", "reject-halt", "expire"],
)
async def test_rejected_or_expired_signal_approval_stops_the_turn(governed, decision):
    handler, core, effects, note = governed(_approval_on("SignalReceived"))
    task = asyncio.create_task(run(handler))
    await _pending(core, task)
    core.decision = decision

    with pytest.raises(GovernanceHaltError):
        await asyncio.wait_for(task, 2)
    assert effects == []
    assert not note.exists()
    assert core.types() == ["SignalReceived"]


async def test_failed_approval_wait_stops_the_turn(governed):
    handler, core, effects, note = governed(_approval_on("SignalReceived"))
    core.decision = CoreOpenBoxAuthError("Authentication rejected (HTTP 401)")

    with pytest.raises(OpenBoxAuthError):
        await asyncio.wait_for(run(handler), 2)
    assert effects == []
    assert not note.exists()


@pytest.mark.parametrize(
    "verdict,error",
    [(Verdict.BLOCK, GovernanceBlockedError), (Verdict.HALT, GovernanceHaltError)],
)
@pytest.mark.parametrize("event_type", ["SignalReceived", "WorkflowStarted"])
async def test_entry_stop_verdict_raises_before_the_graph(governed, event_type, verdict, error):
    handler, core, effects, note = governed(
        {event_type: EvaluationResult(verdict=verdict, reason="prompt not allowed")}
    )

    with pytest.raises(error, match="prompt not allowed"):
        await asyncio.wait_for(run(handler), 2)
    assert effects == []
    assert not note.exists()
    assert "ActivityStarted" not in core.types()
    closed = [p for p in core.sent if p["event_type"] == "WorkflowCompleted"]
    # A session the SDK opened is closed; a stopped signal never opened one.
    assert len(closed) == (event_type == "WorkflowStarted")


async def test_workflow_started_approval_waits_then_rejection_closes_the_turn(governed):
    handler, core, effects, note = governed(_approval_on("WorkflowStarted"))
    task = asyncio.create_task(run(handler))
    await _pending(core, task)
    assert effects == []
    core.decision = ApprovalResult(verdict=Verdict.BLOCK, reason="rejected")

    with pytest.raises(GovernanceHaltError):
        await asyncio.wait_for(task, 2)
    assert effects == []
    assert not note.exists()
    assert core.types() == ["SignalReceived", "WorkflowStarted", "WorkflowCompleted"]
    assert core.sent[-1]["status"] == "failed"


async def test_pre_screen_block_raises_without_a_closing_event(governed):
    """A stop must raise even when the closing WorkflowCompleted is disabled."""
    handler, core, effects, _ = governed(
        {"ActivityStarted": EvaluationResult(verdict=Verdict.BLOCK, reason="bad prompt")},
        send_chain_end_event=False,
    )

    with pytest.raises(GovernanceBlockedError, match="bad prompt"):
        await asyncio.wait_for(run(handler), 2)
    assert effects == []
    assert "WorkflowCompleted" not in core.types()


async def test_action_block_after_approved_entry_is_recovered_by_the_graph(governed):
    """Entry approval does not change action-level enforcement: a BLOCKed tool
    never runs and the graph's own error handling recovers the turn."""
    verdicts = _approval_on("SignalReceived")
    verdicts["write_note"] = EvaluationResult(verdict=Verdict.BLOCK, reason="no notes")
    handler, core, effects, note = governed(verdicts)
    task = asyncio.create_task(run(handler))
    await _pending(core, task)
    core.decision = ApprovalResult(verdict=Verdict.ALLOW)
    await asyncio.wait_for(task, 2)

    assert effects == ["llm", "llm"]
    assert not note.exists()
