"""Failing to obtain or attach credentials blocks in every mode; it never fails open.

A signing error is not an outage: no retry, no ``on_api_error``, and nothing
is sent unsigned — on the first attempt or when re-signing a retry. (Workload
bootstrap and token failures on the base SDK's path are covered in
``test_workload_identity.py``.)
"""

from __future__ import annotations

import base64

import httpx
import pytest

import openbox_langgraph.client as client_module
from openbox_langgraph.client import GovernanceClient
from openbox_langgraph.errors import OpenBoxConfigError
from openbox_langgraph.types import LangChainGovernanceEvent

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
        timestamp="2026-12-09T00:00:00Z",
        activity_id=activity_id,
        activity_type="tool_call",
    )


def _signed_client(on_api_error: str, responses: list[httpx.Response]):
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        played = responses[min(len(requests), len(responses)) - 1]
        return httpx.Response(played.status_code, content=played.content)

    client = GovernanceClient(
        api_url="https://core.openbox.ai",
        api_key="obx_test_abc",
        on_api_error=on_api_error,
        agent_did=DID,
        agent_private_key=PRIVATE_KEY,
    )
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    client._sync_client = httpx.Client(transport=httpx.MockTransport(respond))
    return client, requests


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
async def test_signing_failure_blocks_and_sends_nothing(monkeypatch, on_api_error):
    def broken_key(**kwargs):
        raise ValueError("private key cannot sign")

    monkeypatch.setattr(client_module, "create_agent_identity_headers", broken_key)
    allow = httpx.Response(200, json={"verdict": "allow"})
    client, requests = _signed_client(on_api_error, [allow])

    with pytest.raises(OpenBoxConfigError, match="credentials"):
        await client.evaluate_event(_event())
    with pytest.raises(OpenBoxConfigError, match="credentials"):
        client.evaluate_event_sync(_event("act-2"))
    with pytest.raises(OpenBoxConfigError, match="credentials"):
        await client.evaluate_raw({"event_type": "ActivityStarted"})
    await client.close()

    assert requests == []


@pytest.mark.parametrize("on_api_error", ["fail_open", "fail_closed"])
async def test_signing_failure_on_a_retry_is_not_an_outage(monkeypatch, on_api_error):
    real_sign = client_module.create_agent_identity_headers
    calls = {"n": 0}

    def sign_once(**kwargs):
        calls["n"] += 1
        if calls["n"] > 1:
            raise ValueError("key rotated away mid-call")
        return real_sign(**kwargs)

    monkeypatch.setattr(client_module, "create_agent_identity_headers", sign_once)
    client, requests = _signed_client(
        on_api_error, [httpx.Response(503), httpx.Response(200, json={"verdict": "allow"})]
    )

    with pytest.raises(OpenBoxConfigError, match="credentials"):
        await client.evaluate_event(_event())
    await client.close()

    assert len(requests) == 1, "the unsigned retry was never sent"
