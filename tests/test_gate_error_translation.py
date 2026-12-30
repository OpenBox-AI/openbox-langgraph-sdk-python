"""`_gate_evaluate` translates base-SDK outcomes into this SDK's contract.

The single seam between `gate.aevaluate` (base `EvaluationResult` + `openbox_core`
exceptions) and the handler's expectation (`GovernanceVerdictResponse | None` +
`openbox_langgraph.errors`). Tested with fake gates so each outcome is forced
deterministically:

- client-synthesized fail-open fallback -> None (keeps the pre-screen-None ->
  callback re-evaluation -> PII-redaction path firing);
- ``GovernanceAPIError`` (network failure) -> ``OpenBoxNetworkError``;
- ``ContractError`` (a malformed envelope = an SDK-side mapping bug) -> logged at
  ERROR and raised as ``OpenBoxConfigError``: an event Core never evaluated
  never lets its action through, whatever ``on_api_error`` says;
- any OTHER error is not an outage: it propagates unchanged (fails closed),
  logged at ERROR, under both policies;
- a real BLOCK result -> an enforced verdict, never collapsed to None.
"""

from __future__ import annotations

import logging

import pytest
from openbox_core.contracts.results import EvaluationResult
from openbox_core.contracts.results import Verdict as CoreVerdict
from openbox_core.errors import ContractError, GovernanceAPIError
from openbox_core.errors import OpenBoxAuthError as CoreAuthError
from openbox_core.errors import OpenBoxConfigError as CoreConfigError
from openbox_core.errors import OpenBoxSigningError as CoreSigningError

from openbox_langgraph.client import GovernanceClient, _gate_evaluate
from openbox_langgraph.errors import (
    OpenBoxAuthError,
    OpenBoxConfigError,
    OpenBoxNetworkError,
    OpenBoxSigningError,
)
from openbox_langgraph.types import LangChainGovernanceEvent, Verdict


def _event() -> LangChainGovernanceEvent:
    return LangChainGovernanceEvent(
        source="workflow-telemetry",
        event_type="ToolStarted",
        workflow_id="wf-1",
        run_id="run-1",
        workflow_type="Agent",
        task_queue="langgraph",
        timestamp="2026-07-02T00:00:00Z",
        activity_id="act-1",
        activity_type="tool_call",
    )


class _Gate:
    """Minimal gate stand-in: returns a fixed result or raises a fixed error."""

    def __init__(
        self, *, result: EvaluationResult | None = None, exc: Exception | None = None
    ) -> None:
        self._result = result
        self._exc = exc

    async def aevaluate(self, _envelope: object) -> EvaluationResult:
        if self._exc is not None:
            raise self._exc
        assert self._result is not None
        return self._result


@pytest.mark.parametrize(
    "error, expected",
    [
        (CoreAuthError("rejected"), OpenBoxAuthError),
        (CoreSigningError("revoked", "workload_identity_revoked"), OpenBoxSigningError),
        (CoreConfigError("invalid bootstrap"), OpenBoxConfigError),
    ],
)
async def test_auth_and_configuration_errors_never_become_fallback_allow(error, expected):
    with pytest.raises(expected):
        await _gate_evaluate(_Gate(exc=error), _event())


async def test_rejected_gate_event_is_not_deduplicated_into_allow() -> None:
    client = GovernanceClient(
        api_url="https://core.example.test",
        api_key="obx_test_key",
        gate=_Gate(exc=CoreAuthError("rejected")),
    )
    for _ in range(2):
        with pytest.raises(OpenBoxAuthError):
            await client.evaluate_event(_event())


async def test_contract_error_is_logged_and_never_allows(caplog) -> None:
    gate = _Gate(exc=ContractError("malformed envelope"))
    with caplog.at_level(logging.ERROR), pytest.raises(OpenBoxConfigError):
        await _gate_evaluate(gate, _event())  # type: ignore[arg-type]
    assert any(
        r.levelno == logging.ERROR and "invalid governance event" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.asyncio
async def test_governance_api_error_becomes_langgraph_network_error() -> None:
    gate = _Gate(exc=GovernanceAPIError("core unreachable"))
    with pytest.raises(OpenBoxNetworkError):
        await _gate_evaluate(gate, _event())  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_client_synthesized_fallback_collapses_to_none() -> None:
    gate = _Gate(result=EvaluationResult.fallback_allow("network fallback"))
    resp = await _gate_evaluate(gate, _event())  # type: ignore[arg-type]
    assert resp is None


async def test_unexpected_error_is_never_failed_open(caplog) -> None:
    # The base SDK raises a non-httpx send error on purpose so it fails closed;
    # it must never be laundered into None (an implicit ALLOW).
    gate = _Gate(exc=ValueError("not an outage"))
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError):
        await _gate_evaluate(gate, _event())  # type: ignore[arg-type]
    assert any("action blocked" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_real_block_result_is_enforced() -> None:
    blocked = EvaluationResult(verdict=CoreVerdict.BLOCK, reason="policy", raw={"verdict": "block"})
    resp = await _gate_evaluate(_Gate(result=blocked), _event())  # type: ignore[arg-type]
    assert resp is not None
    assert resp.verdict == Verdict.BLOCK
