"""Core outages are retried inside the timeout budget, then follow ``on_api_error``.

Outage = 5xx, timeout or connection error. Other 4xx without ``refusal: true``
are request errors: not retried, straight to ``on_api_error``. Every fail-open
is logged at ERROR, with Core's status and message, on this client's own
transport and on the default (base SDK) path alike. Both transports retry
through the base SDK's helper, so they share its attempt budget, and every
attempt of one evaluation carries the same ``Idempotency-Key``. A non-httpx
error is not an outage: it fails closed without a retry.
"""

from __future__ import annotations

import base64
import http.server
import json
import logging
import threading
import time
from typing import Annotated, Any, TypedDict

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from openbox_core.client import _EVALUATE_MAX_ATTEMPTS as ATTEMPTS

from openbox_langgraph.client import GovernanceClient
from openbox_langgraph.config import initialize
from openbox_langgraph.errors import OpenBoxNetworkError
from openbox_langgraph.identity import OPENBOX_AGENT_NONCE_HEADER
from openbox_langgraph.langgraph_handler import OpenBoxLangGraphHandler
from openbox_langgraph.types import LangChainGovernanceEvent, Verdict

FAIL_OPEN_LOG = "action allowed without policy evaluation (fail_open)"
DID = "did:aip:550e8400-e29b-41d4-a716-446655440000"
PRIVATE_KEY = base64.b64encode(bytes(range(32))).decode("ascii")


def _event(activity_id: str = "act-1") -> LangChainGovernanceEvent:
    return LangChainGovernanceEvent(
        source="workflow-telemetry",
        event_type="ToolStarted",
        workflow_id="wf-1",
        run_id="run-1",
        workflow_type="Agent",
        task_queue="langgraph",
        timestamp="2026-12-08T00:00:00Z",
        activity_id=activity_id,
        activity_type="tool_call",
    )


def _client(responses, on_api_error="fail_open", timeout=5.0, **kwargs) -> tuple:
    """A client whose transport plays ``responses`` in order (the last one repeats)."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        outcome = responses[min(len(requests), len(responses)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        # A fresh response per request: a played response cannot be read twice.
        return httpx.Response(outcome.status_code, content=outcome.content)

    client = GovernanceClient(
        api_url="https://core.openbox.ai",
        api_key="obx_test_abc",
        on_api_error=on_api_error,
        timeout=timeout,
        **kwargs,
    )
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client._sync_client = httpx.Client(transport=httpx.MockTransport(handler))
    return client, requests


def _fail_open_logged(caplog) -> bool:
    return any(
        r.levelno == logging.ERROR and FAIL_OPEN_LOG in r.getMessage() for r in caplog.records
    )


async def test_timeout_is_retried_then_fails_open_with_an_error_log(caplog):
    client, requests = _client([httpx.ReadTimeout("slow core")])

    with caplog.at_level(logging.ERROR, logger="openbox_langgraph.client"):
        result = await client.evaluate_event(_event())
    await client.close()

    assert result is None
    assert len(requests) == ATTEMPTS
    assert _fail_open_logged(caplog)


@pytest.mark.parametrize(
    "first",
    [httpx.ConnectError("refused"), httpx.Response(503, json={"code": 503})],
    ids=["network", "5xx"],
)
async def test_outage_then_answer_returns_the_real_verdict(first):
    client, requests = _client([first, httpx.Response(200, json={"verdict": "block"})])

    result = await client.evaluate_event(_event())
    sync_result = client.evaluate_event_sync(_event("act-2"))
    await client.close()

    assert result is not None and result.verdict == Verdict.BLOCK
    assert sync_result is not None and sync_result.verdict == Verdict.BLOCK
    assert len(requests) == 3  # async: outage + answer; sync: answer


async def test_persistent_outage_fails_closed_after_retries():
    client, requests = _client([httpx.Response(502)], on_api_error="fail_closed")

    with pytest.raises(OpenBoxNetworkError):
        await client.evaluate_event(_event())
    with pytest.raises(OpenBoxNetworkError):
        client.evaluate_event_sync(_event("act-2"))
    await client.close()

    assert len(requests) == 2 * ATTEMPTS


async def test_retries_stay_inside_the_timeout_budget(monkeypatch):
    monkeypatch.setattr("openbox_core.client._RETRY_BACKOFF_SECONDS", 0.2)
    client, requests = _client([httpx.ReadTimeout("slow core")], timeout=0.5)

    started = time.monotonic()
    assert await client.evaluate_event(_event()) is None
    await client.close()

    assert time.monotonic() - started < 0.5
    assert len(requests) == 2  # the 0.4s pause after attempt 2 would overrun the budget


@pytest.fixture
def slow_core():
    """A real local Core stand-in that answers ALLOW after ``delay`` seconds."""
    hits: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        delay = 0.0

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            hits.append(self.path)
            time.sleep(Handler.delay)
            payload = json.dumps({"verdict": "allow"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", Handler, hits
    server.shutdown()
    server.server_close()


async def test_slow_core_inside_the_timeout_answers_on_the_first_attempt(slow_core):
    """The first attempt keeps the full timeout: a Core slower than any share
    of it, but inside it, must answer — not be cut off and failed open."""
    url, handler, hits = slow_core
    handler.delay = 0.6
    client = GovernanceClient(api_url=url, api_key="obx_test_abc", timeout=1.0)
    client._client = httpx.AsyncClient(trust_env=False)
    client._sync_client = httpx.Client(trust_env=False)

    result = await client.evaluate_event(_event())
    sync_result = client.evaluate_event_sync(_event("act-2"))
    await client.close()

    assert result is not None and result.verdict == Verdict.ALLOW
    assert sync_result is not None and sync_result.verdict == Verdict.ALLOW
    assert len(hits) == 2, "a slow answer inside the timeout was retried"


async def test_first_attempt_gets_the_full_timeout_and_retries_only_the_rest():
    client, requests = _client(
        [httpx.Response(503), httpx.Response(200, json={"verdict": "allow"})], timeout=5.0
    )

    await client.evaluate_event(_event())
    await client.close()

    first, retry = (r.extensions["timeout"]["read"] for r in requests)
    assert first == 5.0
    assert 0 < retry < 5.0


async def test_each_retry_is_freshly_signed():
    client, requests = _client(
        [httpx.Response(503), httpx.Response(200, json={"verdict": "allow"})],
        agent_did=DID,
        agent_private_key=PRIVATE_KEY,
    )

    await client.evaluate_event(_event())
    await client.close()

    nonces = [r.headers[OPENBOX_AGENT_NONCE_HEADER] for r in requests]
    assert len(nonces) == 2 and nonces[0] != nonces[1], "a resent nonce is a replay"


@pytest.mark.parametrize("status", [400, 404, 409, 413, 422])
async def test_other_4xx_is_not_retried_and_follows_on_api_error(status, caplog):
    body = {"code": status, "message": "bad request"}
    open_client, open_requests = _client([httpx.Response(status, json=body)])
    closed_client, closed_requests = _client(
        [httpx.Response(status, json=body)], on_api_error="fail_closed"
    )

    with caplog.at_level(logging.ERROR, logger="openbox_langgraph.client"):
        assert await open_client.evaluate_event(_event()) is None
    with pytest.raises(OpenBoxNetworkError, match=f"HTTP {status}"):
        await closed_client.evaluate_event(_event())
    await open_client.close()
    await closed_client.close()

    assert len(open_requests) == 1
    assert len(closed_requests) == 1
    assert _fail_open_logged(caplog)


async def test_retries_of_one_evaluation_share_one_idempotency_key():
    client, requests = _client(
        [httpx.Response(503), httpx.Response(200, json={"verdict": "allow"})]
    )

    await client.evaluate_event(_event())
    client.evaluate_event_sync(_event("act-2"))
    await client.close()

    keys = [r.headers.get("idempotency-key") for r in requests]
    assert len(keys) == 3
    assert keys[0] and keys[0] == keys[1], "a retry must replay the same evaluation"
    assert keys[2] and keys[2] != keys[0], "a new evaluation needs its own key"


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
async def test_a_non_httpx_send_error_fails_closed_without_retry(on_api_error, caplog):
    client, requests = _client([RuntimeError("bug in a transport hook")], on_api_error)

    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError):
        await client.evaluate_event(_event())
    with pytest.raises(RuntimeError):
        client.evaluate_event_sync(_event("act-2"))
    await client.close()

    assert len(requests) == 2, "not an outage: never retried"
    assert not _fail_open_logged(caplog)


async def test_fail_open_log_carries_cores_status_and_message(caplog):
    body = {"code": 503, "message": "database unavailable"}
    client, _ = _client([httpx.Response(503, json=body)])

    with caplog.at_level(logging.ERROR, logger="openbox_langgraph.client"):
        assert await client.evaluate_event(_event()) is None
    await client.close()

    assert any(
        FAIL_OPEN_LOG in r.getMessage() and "HTTP 503: database unavailable" in r.getMessage()
        for r in caplog.records
    )


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _tool_graph(effects: list[str]) -> Any:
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


async def test_every_default_path_fail_open_is_logged_at_error(monkeypatch, caplog):
    """Default handler (base SDK transport) during an outage: the entry events,
    the callback-owned LLM and tool events and the close all fail open, and
    each of those evaluations is logged at ERROR exactly once — none of them
    only as a WARNING, and none twice."""
    evaluations: list[str] = []

    def core(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/evaluate"):
            evaluations.append(request.headers["idempotency-key"])
            return httpx.Response(503, json={"code": 503, "message": "database unavailable"})
        return httpx.Response(200, json={"verdict": "allow"})

    async def asend(self, request, **kwargs):
        return core(request)

    monkeypatch.setattr(httpx.AsyncClient, "send", asend)
    monkeypatch.setattr(httpx.Client, "send", lambda self, request, **kwargs: core(request))
    initialize("https://core.example.test", "obx_test_outage", validate=False)
    effects: list[str] = []
    governed = OpenBoxLangGraphHandler(graph=_tool_graph(effects))
    try:
        with caplog.at_level(logging.WARNING):
            await governed.ainvoke(
                {"messages": [HumanMessage(content="send the report")]},
                config={"configurable": {"thread_id": "outage"}},
            )
    finally:
        await governed._core_runtime.aclose()

    assert effects == ["llm", "tool", "llm"]  # fail_open: the turn ran
    distinct = list(dict.fromkeys(evaluations))
    assert len(distinct) >= 6, distinct  # signal, start, pre-screen, LLM, tool, close
    assert all(evaluations.count(key) == ATTEMPTS for key in distinct)
    alarms = [r for r in caplog.records if FAIL_OPEN_LOG in r.getMessage()]
    assert all(r.levelno == logging.ERROR for r in alarms)
    assert len(alarms) == len(distinct)
    assert all("HTTP 503: database unavailable" in r.getMessage() for r in alarms)
