"""A tool's ActivityStarted and every hook nested inside it carry ONE activity_input shape.

Regression: the tool callback sent ``activity_input=[{...args}]`` while the bound
hook context carried the bare ``{...args}`` dict, so a rule on
``activity_input[0].destination_document_id`` allowed the upload's start event
and then blocked the upload's own file hook. These tests copy a real file through
a governed tool against a Core stand-in that applies exactly that rule to every
event of the activity.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated, Any, TypedDict

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from openbox_core.client import EvaluationClient
from openbox_core.contracts.results import EvaluationResult, Verdict

import openbox_langgraph.langgraph_handler as handler_module
from openbox_langgraph.config import initialize
from openbox_langgraph.errors import OpenBoxError
from openbox_langgraph.langgraph_handler import (
    OpenBoxLangGraphHandler,
    OpenBoxLangGraphHandlerOptions,
)

PERMITTED = "doc-permitted"
FORBIDDEN = "doc-forbidden"
TOOL_TYPES = {"upload_document": "custom", "ping_document": "custom"}


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _first_arg(payload: dict[str, Any], key: str) -> Any:
    activity_input = payload.get("activity_input")
    first = activity_input[0] if isinstance(activity_input, list) and activity_input else None
    return first.get(key) if isinstance(first, dict) else None


@pytest.fixture
async def governed(monkeypatch, tmp_path):
    """Build a governed upload graph; Core allows only the permitted destination."""
    sent: list[dict[str, Any]] = []
    registered: list[Any] = []
    handlers: list[OpenBoxLangGraphHandler] = []

    def evaluate(client, payload):
        if payload.get("activity_type") not in TOOL_TYPES:
            return EvaluationResult(verdict=Verdict.ALLOW)
        sent.append(payload)
        if payload.get("activity_type") == "ping_document":
            return EvaluationResult(verdict=Verdict.ALLOW)
        if payload.get("event_type") != "ActivityStarted":
            return EvaluationResult(verdict=Verdict.ALLOW)
        if _first_arg(payload, "destination_document_id") == PERMITTED:
            return EvaluationResult(verdict=Verdict.ALLOW)
        return EvaluationResult(verdict=Verdict.BLOCK, reason="destination not permitted")

    async def aevaluate(client, payload):
        return evaluate(client, payload)

    def no_network(*args, **kwargs):
        raise AssertionError("Unexpected network request")

    monkeypatch.setattr(EvaluationClient, "evaluate", evaluate)
    monkeypatch.setattr(EvaluationClient, "aevaluate", aevaluate)
    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr(httpx.AsyncClient, "send", no_network)
    real_register = handler_module.register_activity

    def spy_register(runtime, trace_id, ctx):
        registered.append(ctx)
        real_register(runtime, trace_id, ctx)

    monkeypatch.setattr(handler_module, "register_activity", spy_register)
    initialize("https://core.example.test", "obx_test_input_shape", validate=False)

    source = tmp_path / "source.bin"
    source.write_bytes(b"quarterly report \x00\x01\x02" * 64)
    outbox = tmp_path / "outbox"
    outbox.mkdir()

    def build(*, sync_tool: bool, trace_fallback: bool, call: dict[str, Any]):
        def upload(source_path: str, destination_document_id: str) -> str:
            data = Path(source_path).read_bytes()
            (outbox / f"{destination_document_id}.bin").write_bytes(data)
            return "uploaded"

        async def aupload(source_path: str, destination_document_id: str) -> str:
            return upload(source_path, destination_document_id)

        def ping() -> str:
            return source.read_text(errors="ignore")[:4]

        upload_tool = tool("upload_document", description="Upload a document")(
            upload if sync_tool else aupload
        )
        ping_tool = tool("ping_document", description="Read the source document")(ping)

        def agent(state):
            if any(msg.type == "tool" for msg in state["messages"]):
                return {"messages": [AIMessage(content="done")]}
            return {"messages": [AIMessage(content="", tool_calls=[call])]}

        graph = StateGraph(State)
        graph.add_node("agent", agent)
        graph.add_node("tools", ToolNode([upload_tool, ping_tool], handle_tool_errors=False))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges(
            "agent", lambda s: "tools" if s["messages"][-1].tool_calls else END
        )
        graph.add_edge("tools", "agent")
        options = OpenBoxLangGraphHandlerOptions(
            tool_type_map=dict(TOOL_TYPES),
            # A subagent resolver leaves the tool to the consumer's own events
            # and trace registration instead of the LangChain callback.
            resolve_subagent_name=(lambda event: None) if trace_fallback else None,
        )
        handler = OpenBoxLangGraphHandler(graph=graph.compile(), options=options)
        assert (handler._activity_bridge is None) is trace_fallback
        handlers.append(handler)
        return handler

    yield build, sent, registered, source, outbox
    for handler in handlers:
        await handler._core_runtime.aclose()


def _upload_call(destination: str, source: Path) -> dict[str, Any]:
    return {
        "name": "upload_document",
        "args": {"source_path": str(source), "destination_document_id": destination},
        "id": "call-upload",
    }


async def _run(handler: OpenBoxLangGraphHandler) -> None:
    await handler.ainvoke(
        {"messages": [HumanMessage(content="upload the report")]},
        config={"configurable": {"thread_id": "input-shape"}},
    )


@pytest.mark.parametrize("trace_fallback", [False, True], ids=["callback", "trace-fallback"])
@pytest.mark.parametrize("sync_tool", [False, True], ids=["async-tool", "sync-tool"])
async def test_permitted_upload_passes_its_own_file_hooks(governed, sync_tool, trace_fallback):
    build, sent, registered, source, outbox = governed
    handler = build(
        sync_tool=sync_tool, trace_fallback=trace_fallback, call=_upload_call(PERMITTED, source)
    )

    await _run(handler)

    copied = outbox / f"{PERMITTED}.bin"
    assert copied.exists(), "the permitted upload was blocked"
    assert hashlib.sha256(copied.read_bytes()).hexdigest() == hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    hooks = [p for p in sent if p.get("hook_trigger")]
    lifecycle = [p for p in sent if p["event_type"] == "ActivityStarted" and p not in hooks]
    assert len(lifecycle) == 1
    assert hooks, "the file copy produced no governed hook event"
    expected = [
        {"source_path": str(source), "destination_document_id": PERMITTED},
        {"__openbox": {"tool_type": "custom"}},
    ]
    assert lifecycle[0]["activity_input"] == expected
    # Same activity, same input shape, on every hook nested in the tool.
    for hook in hooks:
        assert hook["activity_id"] == lifecycle[0]["activity_id"]
        assert hook["activity_input"] == expected
    if trace_fallback:
        assert [ctx.activity_input for ctx in registered] == [expected]


@pytest.mark.parametrize("trace_fallback", [False, True], ids=["callback", "trace-fallback"])
@pytest.mark.parametrize("sync_tool", [False, True], ids=["async-tool", "sync-tool"])
async def test_forbidden_upload_writes_nothing(governed, sync_tool, trace_fallback):
    build, _, _, source, outbox = governed
    handler = build(
        sync_tool=sync_tool, trace_fallback=trace_fallback, call=_upload_call(FORBIDDEN, source)
    )

    with pytest.raises(OpenBoxError):
        await _run(handler)

    assert list(outbox.iterdir()) == []


@pytest.mark.parametrize("trace_fallback", [False, True], ids=["callback", "trace-fallback"])
async def test_no_argument_tool_hooks_carry_the_start_shape(governed, trace_fallback):
    build, sent, registered, _, _ = governed
    call = {"name": "ping_document", "args": {}, "id": "call-ping"}
    handler = build(sync_tool=True, trace_fallback=trace_fallback, call=call)

    await _run(handler)

    expected = [{}, {"__openbox": {"tool_type": "custom"}}]
    hooks = [p for p in sent if p.get("hook_trigger")]
    assert hooks
    starts = [p for p in sent if p["event_type"] == "ActivityStarted"]
    assert all(p["activity_input"] == expected for p in starts)
    if trace_fallback:
        assert [ctx.activity_input for ctx in registered] == [expected]
