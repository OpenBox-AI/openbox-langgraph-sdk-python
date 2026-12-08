"""Core outages are retried inside the timeout budget, then follow ``on_api_error``.

Outage = 5xx, timeout or network error. Other 4xx without ``refusal: true`` are
request errors: not retried, straight to ``on_api_error``. Every fail-open is
logged at ERROR so an unevaluated action is never silent.
"""

from __future__ import annotations

import base64
import http.server
import json
import logging
import threading
import time

import httpx
import pytest
from openbox_core.contracts.results import EvaluationResult

import openbox_langgraph.client as client_module
from openbox_langgraph.client import GovernanceClient, _collapse_client_synthesized_fallback
from openbox_langgraph.errors import OpenBoxNetworkError
from openbox_langgraph.identity import OPENBOX_AGENT_NONCE_HEADER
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
    assert len(requests) == 1 + len(client_module._RETRY_BACKOFF_SECONDS)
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

    assert len(requests) == 2 * (1 + len(client_module._RETRY_BACKOFF_SECONDS))


async def test_retries_stay_inside_the_timeout_budget(monkeypatch):
    monkeypatch.setattr(client_module, "_RETRY_BACKOFF_SECONDS", (0.2, 0.4, 0.8))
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


def test_base_sdk_fail_open_is_logged_at_error(caplog):
    """The default handler evaluates through the base SDK; its client-side
    fallback ALLOW is collapsed here and must be logged the same way."""
    with caplog.at_level(logging.ERROR, logger="openbox_langgraph.client"):
        result = _collapse_client_synthesized_fallback(
            EvaluationResult.fallback_allow("Governance API unreachable: timed out")
        )

    assert result is None
    assert _fail_open_logged(caplog)
