"""OpenBox LangGraph SDK — Governance HTTP Client."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import uuid
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn

import httpx
from openbox_core.client import (
    FAIL_OPEN_LOG_MESSAGE,
    IDEMPOTENCY_HEADER,
    REQUEST_ID_HEADER,
    asend_with_outage_retry,
    check_expiration,
    send_with_outage_retry,
    status_detail,
)
from openbox_core.contracts.results import EvaluationResult, parse_wire_verdict
from openbox_core.contracts.results import Verdict as _CoreVerdict
from openbox_core.errors import REFUSAL_STATUS_CODES, classify_refusal
from openbox_core.errors import ContractError as _CoreContractError
from openbox_core.errors import GovernanceAPIError as _CoreGovernanceAPIError
from openbox_core.errors import OpenBoxError as _CoreOpenBoxError

from openbox_langgraph.core_events import to_envelope
from openbox_langgraph.errors import (
    GovernanceBlockedError,
    OpenBoxConfigError,
    OpenBoxError,
    OpenBoxNetworkError,
    _raise_core_error,
)
from openbox_langgraph.identity import (
    AgentIdentityConfig,
    create_agent_identity_headers,
    parse_optional_agent_identity_config,
    parse_optional_workload_private_key,
)
from openbox_langgraph.types import (
    ApprovalResponse,
    GovernanceVerdictResponse,
    LangChainGovernanceEvent,
    Verdict,
    parse_approval_response,
    to_server_event_type,
)

if TYPE_CHECKING:
    from openbox_core.client import EvaluationClient
    from openbox_core.gate import GovernanceGate

_SDK_PACKAGE_VERSION = "1.3.0"
_SDK_IDENTIFIER = f"openbox-langgraph-python-v{_SDK_PACKAGE_VERSION}"

_logger = logging.getLogger(__name__)

_EVALUATE_PATH = "/api/v1/governance/evaluate"
_APPROVAL_PATH = "/api/v1/governance/approval"

# Set while sending an event no action waits on (closing a turn that already stopped).
_TELEMETRY_ONLY: ContextVar[bool] = ContextVar("openbox_langgraph_telemetry_only", default=False)


@contextlib.contextmanager
def telemetry_only() -> Iterator[None]:
    """Mark the sends inside as telemetry: if Core cannot take them, no action ran
    ungoverned, so the "action allowed/blocked" alarm is logged as a WARNING."""
    token = _TELEMETRY_ONLY.set(True)
    try:
        yield
    finally:
        _TELEMETRY_ONLY.reset(token)


class _TelemetryOnlyAlarmFilter(logging.Filter):
    """Downgrades the governance-unavailable alarm (this SDK's and the base SDK's)
    to WARNING inside :func:`telemetry_only`; leaves every other record alone."""

    def filter(self, record: logging.LogRecord) -> bool:
        if (
            _TELEMETRY_ONLY.get()
            and isinstance(record.msg, str)
            and record.msg.startswith("OpenBox governance unavailable")
        ):
            record.msg = "OpenBox telemetry not delivered (no action depended on it): %s"
            record.levelno, record.levelname = logging.WARNING, "WARNING"
        return True


_alarm_filter = _TelemetryOnlyAlarmFilter()
_logger.addFilter(_alarm_filter)
logging.getLogger("openbox_core.client").addFilter(_alarm_filter)


def _wire_body(body: Any) -> dict[str, Any]:
    """A 2xx evaluate body with its verdict read by the base SDK's exact
    ``parse_wire_verdict`` and written back as ``verdict``.

    Not a JSON object, or no verdict spelled exactly as Core sends it (the
    v1.0 ``action`` only when ``verdict`` is absent): a contract violation
    that blocks under every ``on_api_error``, logged at ERROR — never the
    loose parser's ALLOW. Writing the parsed verdict back means a v1.0
    ``action``-only body reaches ``EvaluationResult.from_dict`` and raw-dict
    callers as the same verdict.
    """
    verdict = parse_wire_verdict(body)
    if verdict is None:
        why = repr(body.get("verdict")) if isinstance(body, dict) else "not a JSON object"
        _logger.error("OpenBox Core returned no valid verdict — action blocked: %s", why)
        raise GovernanceBlockedError(f"OpenBox Core returned no valid verdict ({why})")
    return {**body, "verdict": verdict.value}


def _fail_closed(exc: Exception) -> NoReturn:
    """Raise a base-SDK failure as this SDK's error. Anything that is not an
    OpenBox error is no outage either: it blocks, unchanged, logged at ERROR."""
    if not isinstance(exc, (_CoreOpenBoxError, OpenBoxError)):
        _logger.error("OpenBox governance call failed — action blocked: %r", exc)
    _raise_core_error(exc)


class _CoreUnavailable(Exception):
    """Core gave no usable answer: an outage that outlasted its retries, or a request
    error. ``on_api_error`` decides what happens next."""


def _response_body(response: httpx.Response) -> Any:
    """The decoded JSON of a 2xx response (``None`` if it is not JSON); raise
    the refusal or the failure otherwise.

    Refusals are classified by the base SDK (401/402/403, or ``refusal: true``)
    so both transports agree on what blocks.
    """
    refusal = classify_refusal(response.status_code, response.content)
    if refusal is not None:
        _raise_core_error(refusal)
    if not response.is_success:
        # 400/404/409/413/422: the same request fails the same way — not retried.
        raise _CoreUnavailable(f"Governance API rejected the request: {status_detail(response)}")
    try:
        return response.json()
    except Exception:
        return None  # not JSON: each route decides what that means


def _network_fallback_result(on_api_error: str, msg: str) -> None:
    """Apply ``on_api_error`` to a failure of this client's own transport.

    fail_closed raises ``OpenBoxNetworkError``; under fail_open the caller
    proceeds unevaluated, and this says so at ERROR — a fail-open is never
    silent. The base SDK logs its own fail-opens the same way.
    """
    if on_api_error == "fail_closed":
        raise OpenBoxNetworkError(msg)
    _logger.error(FAIL_OPEN_LOG_MESSAGE, msg)


def _verdict_from_response_data(data: Any) -> GovernanceVerdictResponse:
    """Parse a real 2xx body (see `_wire_body`) into a `GovernanceVerdictResponse`.

    Routed through the base SDK's `EvaluationResult.from_dict` so `raw` is
    always the full parsed body — the non-empty `raw` is exactly what keeps
    `_collapse_client_synthesized_fallback` from ever mistaking a real
    (even oddly-shaped) Core response for a client-side fallback.
    """
    return GovernanceVerdictResponse.from_result(EvaluationResult.from_dict(_wire_body(data)))


def _collapse_client_synthesized_fallback(
    result: EvaluationResult,
) -> GovernanceVerdictResponse | None:
    """Return `None` ONLY for a client-synthesized fail-open fallback.

    The three-part discriminator matches `EvaluationResult.fallback_allow`
    exactly and nothing else: `fallback_used=True` AND `verdict is ALLOW` AND
    `raw` is empty (no real body was ever parsed). A response body that
    happens to carry `fallback_used: true` alongside a blocking verdict, or
    alongside ALLOW but WITH a real (non-empty) body, is a real Core response
    and must be returned as a `GovernanceVerdictResponse` so callers enforce
    it — never silently collapsed to `None`/implicit-ALLOW.

    The base SDK already logged the fallback at ERROR when it made it, and
    already turned a malformed 2xx into a logged BLOCK with its exact
    ``parse_wire_verdict``.
    """
    if result.fallback_used and result.verdict is _CoreVerdict.ALLOW and not result.raw:
        return None
    return GovernanceVerdictResponse.from_result(result)


async def _gate_evaluate(
    gate: GovernanceGate, event: LangChainGovernanceEvent
) -> GovernanceVerdictResponse | None:
    """Evaluate one lifecycle event through the base SDK's strict gate.

    The single translation seam between `gate.aevaluate`'s base-SDK contract
    (`EvaluationResult`, `openbox_core` exceptions) and this SDK's own
    (`GovernanceVerdictResponse | None`, `openbox_langgraph.errors`):

    - `EvaluationResult.fallback_allow()` (the base client's fail-open, already
      logged at ERROR there) collapses to `None`, so the pre-screen-`None` ->
      callback re-evaluation -> PII-redaction flow keeps firing.
    - `ContractError` (a malformed envelope — a bug in THIS SDK's own
      event->envelope mapping, raised by the strict gate before any send) is
      logged at ERROR and raised as `OpenBoxConfigError`: an event Core never
      evaluated must not let its action through.
    - Every other base error (auth, refusal, a fail_closed outage) is raised as
      this SDK's error: the base SDK already applied its policy, and none of
      them may turn into a fail-open ALLOW.
    - Anything else propagates unchanged. The base SDK raises a non-httpx send
      error on purpose so it fails closed; it is never laundered into `None`.
    """
    try:
        result = await gate.aevaluate(to_envelope(event))
    except _CoreContractError as e:
        _logger.error("OpenBox built an invalid governance event — action blocked: %s", e)
        raise OpenBoxConfigError(f"Invalid governance event: {e}") from e
    except Exception as e:
        _fail_closed(e)
    return _collapse_client_synthesized_fallback(result)


def build_auth_headers(
    api_key: str,
    *,
    method: str | None = None,
    pathname: str | None = None,
    body: bytes | str | None = None,
    agent_identity: AgentIdentityConfig | None = None,
) -> dict[str, str]:
    """Build standard auth headers for governance API calls.

    Compatibility helper for API-key/DID requests. Workload headers are composed
    by the base SDK after bootstrap and token exchange.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": f"OpenBox-LangGraph-SDK/{_SDK_IDENTIFIER}",
        "X-OpenBox-SDK-Version": _SDK_IDENTIFIER,
    }
    if agent_identity:
        if method is None or pathname is None:
            msg = "method and pathname are required when signing OpenBox requests."
            raise OpenBoxConfigError(msg)
        headers.update(
            create_agent_identity_headers(
                did=agent_identity.did,
                private_key=agent_identity.private_key,
                method=method,
                pathname=pathname,
                body=body,
            )
        )
    return headers


@dataclass
class ApprovalPollParams:
    """Parameters for an HITL approval poll request."""

    workflow_id: str
    run_id: str
    activity_id: str


class GovernanceClient:
    """Async HTTP client for the OpenBox Core governance API.

    Uses persistent httpx.AsyncClient instances (lazy-init) to avoid the
    overhead of creating a new TCP connection per governance call.
    """

    def __init__(
        self,
        *,
        api_url: str,
        api_key: str,
        timeout: float = 30.0,  # seconds
        on_api_error: str = "fail_open",
        agent_did: str | None = None,
        agent_private_key: str | None = None,
        gate: GovernanceGate | None = None,
        workload_private_key: str | None = None,
        core_client: EvaluationClient | None = None,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout  # already in seconds
        self._on_api_error = on_api_error
        self._client: httpx.AsyncClient | None = None
        self._sync_client: httpx.Client | None = None
        self._agent_identity = parse_optional_agent_identity_config(
            did=agent_did,
            private_key=agent_private_key,
        )
        workload_private_key = parse_optional_workload_private_key(workload_private_key)
        self._core_client = core_client
        self._owns_core_client = core_client is None and workload_private_key is not None
        if self._owns_core_client:
            from openbox_core.client import EvaluationClient
            from openbox_core.identity import AgentIdentity

            self._core_client = EvaluationClient(
                self._api_url,
                self._api_key,
                timeout_seconds=timeout,
                on_api_error=on_api_error,
                identity=(
                    AgentIdentity.from_private_key(
                        self._agent_identity.did, self._agent_identity.private_key
                    )
                    if self._agent_identity
                    else None
                ),
                workload_private_key=workload_private_key,
                sdk_version=_SDK_PACKAGE_VERSION,
                sdk_engine="langgraph",
            )
        # Optional base-SDK gate. When wired (by the handler, from a core
        # runtime built off the SAME api_url/api_key/timeout/on_api_error),
        # `evaluate_event`'s ASYNC path routes lifecycle events through it
        # instead of this client's own httpx transport — see `evaluate_event`.
        # `None` (the default) preserves the exact legacy transport/serialization
        # for every existing caller that constructs a bare `GovernanceClient()`.
        # The handler also lends its runtime client for sync/raw calls and
        # approval polling, so every path shares the same workload token cache.
        self._gate = gate
        # Deduplication: prevent sending the same (activity_id, event_type) twice
        # within the same workflow run. Keyed by (workflow_id, run_id) so it resets
        # automatically on each new ainvoke() call. Shared by every evaluate_event
        # call site regardless of which transport (gate or legacy httpx) is active
        # for a given call — dedup is a client-level concern, not a transport one.
        self._dedup_run: tuple[str, str] | None = None
        self._dedup_sent: set[tuple[str, str]] = set()

    def _get_client(self) -> httpx.AsyncClient:
        """Return or create the persistent async HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self._client

    def _get_sync_client(self) -> httpx.Client:
        """Return or create the persistent sync HTTP client."""
        if self._sync_client is None or self._sync_client.is_closed:
            self._sync_client = httpx.Client(timeout=self._timeout)
        return self._sync_client

    async def close(self) -> None:
        """Close owned HTTP clients; a borrowed runtime client belongs to its runtime."""
        if self._owns_core_client and self._core_client is not None:
            await self._core_client.aclose()
        if self._client and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        if self._sync_client and not self._sync_client.is_closed:
            self._sync_client.close()
        self._sync_client = None

    # ─────────────────────────────────────────────────────────────
    # Public methods
    # ─────────────────────────────────────────────────────────────

    async def validate_api_key(self) -> None:
        """Validate the API key against the server.

        Raises:
            OpenBoxAuthError: If the key is rejected (401/403).
            OpenBoxNetworkError: If the server is unreachable.
        """
        from openbox_langgraph.errors import OpenBoxAuthError

        if self._core_client is not None:
            try:
                await self._core_client.avalidate_api_key()
            except _CoreOpenBoxError as exc:
                _raise_core_error(exc)
            return

        try:
            client = self._get_client()
            response = await client.get(
                f"{self._api_url}/api/v1/auth/validate",
                headers=self._headers(
                    method="GET",
                    pathname="/api/v1/auth/validate",
                    body=b"",
                ),
            )
            if response.status_code in (401, 403):
                msg = "Invalid API key. Check your API key at dashboard.openbox.ai"
                raise OpenBoxAuthError(msg)
            if not response.is_success:
                msg = f"Cannot reach OpenBox Core at {self._api_url}: HTTP {response.status_code}"
                raise OpenBoxNetworkError(msg)
        except (OpenBoxAuthError, OpenBoxNetworkError):
            raise
        except Exception as e:
            msg = f"Cannot reach OpenBox Core at {self._api_url}: {e}"
            raise OpenBoxNetworkError(msg) from e

    def _is_duplicate(
        self, workflow_id: str, run_id: str, activity_id: str, event_type: str
    ) -> bool:
        """Return True if this (activity_id, event_type) was already sent in this run.

        Resets automatically when (workflow_id, run_id) changes — i.e. on each new
        ainvoke() call, which generates a fresh workflow_id + run_id pair.
        Hook events (evaluate_raw) are never checked here — multiple hooks per
        activity are expected and valid.
        """
        current_run = (workflow_id, run_id)
        if self._dedup_run != current_run:
            self._dedup_run = current_run
            self._dedup_sent = set()
        key = (activity_id, event_type)
        if key in self._dedup_sent:
            return True
        self._dedup_sent.add(key)
        return False

    async def evaluate_event(
        self, event: LangChainGovernanceEvent
    ) -> GovernanceVerdictResponse | None:
        """Send a governance event to OpenBox Core and return the verdict.

        Returns `None` on network failure when `on_api_error` is `fail_open`.
        Silently drops duplicate (activity_id, event_type) pairs within the same run
        — this de-dup pre-check runs BEFORE either transport below, so it applies
        identically whether a `gate` is wired or not.

        When a `gate` was supplied at construction (see `__init__`), the event is
        routed through the base SDK's `EventEnvelope` + `GovernanceGate.aevaluate`
        instead of this client's own httpx transport — see `_gate_evaluate`.
        Overriding `evaluate_event` in a subclass (e.g. the golden-fixture
        harness's `RecordingGovernanceClient`) still fully intercepts either way,
        since the branch lives inside THIS method, never at a call site.

        Args:
            event: The governance event payload to evaluate.

        Raises:
            OpenBoxNetworkError: On network failure when `on_api_error` is `fail_closed`
                (from either transport).
        """
        server_event_type = to_server_event_type(event.event_type)
        if event.activity_id and self._is_duplicate(
            event.workflow_id, event.run_id, event.activity_id, server_event_type
        ):
            if os.environ.get("OPENBOX_DEBUG") == "1":
                print(
                    f"[OpenBox Debug] dedup: dropped duplicate {server_event_type}"
                    f" activity_id={event.activity_id}"
                )
            return None

        if os.environ.get("OPENBOX_DEBUG") == "1":
            import json

            print(
                f"[OpenBox Debug] governance request: "
                f"{json.dumps(event.to_dict(), indent=2, default=str)}"
            )

        if self._gate is not None:
            try:
                return await _gate_evaluate(self._gate, event)
            except Exception:
                self._forget_failed_event(event, server_event_type)
                raise

        payload = event.to_dict()
        payload["event_type"] = server_event_type
        payload["task_queue"] = event.task_queue or "langgraph"
        payload["source"] = "workflow-telemetry"

        if self._core_client is not None:
            try:
                result = await self._core_client.aevaluate(payload)
            except Exception as exc:
                self._forget_failed_event(event, server_event_type)
                _fail_closed(exc)
            return _collapse_client_synthesized_fallback(result)

        # Never evaluated: a resend must reach Core, not dedup to ALLOW.
        try:
            return _verdict_from_response_data(await self._apost(_EVALUATE_PATH, payload))
        except _CoreUnavailable as e:
            self._forget_failed_event(event, server_event_type)
            _network_fallback_result(self._on_api_error, str(e))
            return None
        except Exception as e:
            self._forget_failed_event(event, server_event_type)
            _fail_closed(e)

    def evaluate_event_sync(
        self, event: LangChainGovernanceEvent
    ) -> GovernanceVerdictResponse | None:
        """Sync version of evaluate_event using httpx.Client.

        Used by sync middleware hooks (invoke/stream) to avoid asyncio.run()
        teardown killing the HTTP connection before Core finishes processing.
        """
        server_event_type = to_server_event_type(event.event_type)
        if event.activity_id and self._is_duplicate(
            event.workflow_id, event.run_id, event.activity_id, server_event_type
        ):
            return None

        payload = event.to_dict()
        payload["event_type"] = server_event_type
        payload["task_queue"] = event.task_queue or "langgraph"
        payload["source"] = "workflow-telemetry"

        if self._core_client is not None:
            try:
                result = self._core_client.evaluate(payload)
            except Exception as exc:
                self._forget_failed_event(event, server_event_type)
                _fail_closed(exc)
            return _collapse_client_synthesized_fallback(result)

        if os.environ.get("OPENBOX_DEBUG") == "1":
            import json

            print(
                "[OpenBox Debug] sync governance request:"
                f" {json.dumps(payload, indent=2, default=str)}"
            )

        try:
            return _verdict_from_response_data(self._post(_EVALUATE_PATH, payload))
        except _CoreUnavailable as e:
            self._forget_failed_event(event, server_event_type)
            _network_fallback_result(self._on_api_error, str(e))
            return None
        except Exception as e:
            self._forget_failed_event(event, server_event_type)
            _fail_closed(e)

    async def poll_approval(self, params: ApprovalPollParams) -> ApprovalResponse | None:
        """Poll for HITL approval status.

        Returns `None` on ordinary polling transport failure so the caller can retry.
        Workload authentication and bootstrap failures always raise.

        Args:
            params: Identifiers for the pending approval.
        """
        if self._core_client is not None:
            try:
                result = await self._core_client.apoll_approval(
                    params.workflow_id, params.run_id, params.activity_id
                )
            except _CoreOpenBoxError as exc:
                # A refusal or rejected identity ends the wait as this SDK's error.
                _raise_core_error(exc)
            return ApprovalResponse.from_result(result) if result is not None else None

        try:
            data = await self._apost(
                _APPROVAL_PATH,
                {
                    "workflow_id": params.workflow_id,
                    "run_id": params.run_id,
                    "activity_id": params.activity_id,
                },
            )
            if not isinstance(data, dict):
                return None  # no decision in the body: still pending
            # SDK-side expiration check — run on the raw dict BEFORE parsing
            # (matches openbox_core.client.check_expiration's own call order:
            # check_expiration(data) then ApprovalResult.from_dict(data)).
            # Handles ISO 'Z', ISO offset, and space-separated DB timestamp
            # formats; a malformed timestamp is logged and left un-flagged
            # rather than raised, so one bad timestamp string degrades to
            # "expiration not confirmed" instead of aborting the whole poll.
            check_expiration(data)
            return parse_approval_response(data)
        except OpenBoxError:
            raise  # a refusal or rejected identity ends the wait; never "still pending"
        except Exception:
            return None

    async def evaluate_raw(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Send a pre-built payload to the governance evaluate endpoint.

        Used by hook-level governance where the payload is fully assembled
        by the caller (no event_type translation needed).

        Args:
            payload: The raw dict to POST to the identity-appropriate evaluate route.
        """
        if self._core_client is not None:
            try:
                result = await self._core_client.aevaluate(payload)
            except Exception as exc:
                _fail_closed(exc)
            response = _collapse_client_synthesized_fallback(result)
            if response is None:
                return None
            return {**result.raw, "verdict": response.verdict.value}

        if os.environ.get("OPENBOX_DEBUG") == "1":
            import json

            print(
                f"[OpenBox Debug] span hook request: {json.dumps(payload, indent=2, default=str)}"
            )

        try:
            data = await self._apost(_EVALUATE_PATH, payload)
        except _CoreUnavailable as e:
            _network_fallback_result(self._on_api_error, str(e))
            return None
        except Exception as e:
            _fail_closed(e)
        return _wire_body(data)

    @staticmethod
    def halt_response(reason: str) -> GovernanceVerdictResponse:
        """Build a fail-closed HALT response for when the API is unreachable."""
        return GovernanceVerdictResponse(verdict=Verdict.HALT, reason=reason)

    # ─────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────

    async def _apost(self, path: str, payload: dict[str, Any]) -> Any:
        """POST to Core on this client's own transport and return the decoded 2xx body.

        Same rules as the base SDK, through its retry helper: a refusal raises at
        once; an outage (5xx, timeout, connection error) is retried inside the
        timeout, the first attempt keeping all of it; every attempt is freshly
        signed, and every attempt of one evaluation carries the same
        ``Idempotency-Key``. An outage that outlasts its retries, or another 4xx,
        raises ``_CoreUnavailable`` for ``on_api_error``. Any non-httpx error
        propagates: it is not an outage and must never fail open.
        """
        body = _json_body(payload)
        url = f"{self._api_url}{path}"
        client = self._get_client()
        idempotency_key = uuid.uuid4().hex

        async def send(timeout: Any) -> httpx.Response:
            headers = self._credentials(path, body)
            if path == _EVALUATE_PATH:
                headers[IDEMPOTENCY_HEADER] = headers[REQUEST_ID_HEADER] = idempotency_key
            request = client.build_request(
                "POST", url, headers=headers, content=body, timeout=timeout
            )
            response = await client.send(request, stream=True)
            try:
                await response.aread()
            except Exception:
                # A dropped body cannot turn a known refusal into an outage.
                if response.status_code in REFUSAL_STATUS_CODES:
                    return httpx.Response(response.status_code, request=request)
                raise
            finally:
                # Cancellation at the approval deadline can interrupt a read.
                with contextlib.suppress(Exception):
                    await response.aclose()
            return response

        try:
            response = await asend_with_outage_retry(send, self._timeout)
        except _CoreGovernanceAPIError as e:
            raise _CoreUnavailable(str(e)) from e
        return _response_body(response)

    def _post(self, path: str, payload: dict[str, Any]) -> Any:
        """Blocking :meth:`_apost`."""
        body = _json_body(payload)
        url = f"{self._api_url}{path}"
        client = self._get_sync_client()
        idempotency_key = uuid.uuid4().hex

        def send(timeout: Any) -> httpx.Response:
            headers = self._credentials(path, body)
            if path == _EVALUATE_PATH:
                headers[IDEMPOTENCY_HEADER] = headers[REQUEST_ID_HEADER] = idempotency_key
            request = client.build_request(
                "POST", url, headers=headers, content=body, timeout=timeout
            )
            response = client.send(request, stream=True)
            try:
                response.read()
            except Exception:
                with contextlib.suppress(Exception):
                    response.close()
                if response.status_code in REFUSAL_STATUS_CODES:
                    return httpx.Response(response.status_code, request=request)
                raise
            return response

        try:
            response = send_with_outage_retry(send, self._timeout)
        except _CoreGovernanceAPIError as e:
            raise _CoreUnavailable(str(e)) from e
        return _response_body(response)

    def _forget_failed_event(self, event: LangChainGovernanceEvent, event_type: str) -> None:
        """A caller retrying a rejected event must authenticate again, never dedup to ALLOW."""
        if event.activity_id and self._dedup_run == (event.workflow_id, event.run_id):
            self._dedup_sent.discard((event.activity_id, event_type))

    def _credentials(self, path: str, body: bytes) -> dict[str, str]:
        """Signed headers for one POST attempt. Failing to build them is never an
        outage, so it blocks in every mode, as in the base SDK."""
        try:
            return self._headers(method="POST", pathname=path, body=body)
        except OpenBoxError:
            raise
        except Exception as exc:
            msg = f"Could not obtain or attach OpenBox credentials: {exc}"
            raise OpenBoxConfigError(msg) from exc

    def _headers(self, *, method: str, pathname: str, body: bytes | str | None) -> dict[str, str]:
        return build_auth_headers(
            self._api_key,
            method=method,
            pathname=pathname,
            body=body,
            agent_identity=self._agent_identity,
        )


def _json_body(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
