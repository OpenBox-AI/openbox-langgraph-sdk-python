"""OpenBox LangGraph SDK — Custom exception classes."""

from __future__ import annotations

from typing import NoReturn


class OpenBoxError(Exception):
    """Base class for all OpenBox SDK errors."""


class OpenBoxAuthError(OpenBoxError):
    """Raised when the API key or workload identity is invalid or unauthorized."""


class OpenBoxSigningError(OpenBoxAuthError):
    """Identity proof rejected by Core, with its machine-readable reason code."""

    def __init__(self, message: str, reason_code: str | None = None) -> None:
        self.reason_code = reason_code
        super().__init__(message)


class OpenBoxConfigError(OpenBoxError):
    """Raised when SDK configuration is invalid."""


class OpenBoxNetworkError(OpenBoxError):
    """Raised when the OpenBox Core API is unreachable or returns an error."""


class OpenBoxInsecureURLError(OpenBoxError):
    """Raised when an insecure HTTP URL is used for a non-localhost endpoint."""


def _raise_core_error(exc: Exception) -> NoReturn:
    """Keep base-SDK auth/configuration failures in this SDK's public hierarchy."""
    from openbox_core.errors import GovernanceAPIError as CoreGovernanceAPIError
    from openbox_core.errors import GovernanceBlockedError as CoreGovernanceBlockedError
    from openbox_core.errors import GovernanceHaltError as CoreGovernanceHaltError
    from openbox_core.errors import OpenBoxAuthError as CoreOpenBoxAuthError
    from openbox_core.errors import OpenBoxConfigError as CoreOpenBoxConfigError
    from openbox_core.errors import OpenBoxNetworkError as CoreOpenBoxNetworkError
    from openbox_core.errors import OpenBoxSigningError as CoreOpenBoxSigningError

    if isinstance(exc, CoreGovernanceBlockedError):
        # First: a refusal stays a block, whatever auth class it also carries.
        status = getattr(exc, "status_code", None)
        blocked: GovernanceBlockedError
        if status in (401, 403):
            # The base SDK chains its typed auth error as the refusal's cause.
            auth = exc if isinstance(exc, CoreOpenBoxAuthError) else exc.__cause__
            if isinstance(auth, CoreOpenBoxSigningError):
                blocked = GovernanceSigningRefusedError(str(exc), auth.reason_code)
            else:
                blocked = GovernanceAuthRefusedError(str(exc))
        else:
            blocked = GovernanceBlockedError(str(exc))
        # A refusal from Core keeps its code, status and upgrade link.
        for name in ("refusal_reason", "status_code", "upgrade_url"):
            setattr(blocked, name, getattr(exc, name, None))
        raise blocked from exc
    if isinstance(exc, CoreOpenBoxSigningError):
        raise OpenBoxSigningError(str(exc), exc.reason_code) from exc
    if isinstance(exc, CoreOpenBoxAuthError):
        raise OpenBoxAuthError(str(exc)) from exc
    if isinstance(exc, (CoreOpenBoxNetworkError, CoreGovernanceAPIError)):
        raise OpenBoxNetworkError(str(exc)) from exc
    if isinstance(exc, CoreOpenBoxConfigError):
        raise OpenBoxConfigError(str(exc)) from exc
    if isinstance(exc, CoreGovernanceHaltError):
        raise GovernanceHaltError(str(exc)) from exc
    raise exc


class GovernanceBlockedError(OpenBoxError):
    """Raised when governance returns a BLOCK or HALT verdict, or Core refuses
    to evaluate (HTTP 401/402/403 or a ``refusal: true`` body).

    For a refusal, ``refusal_reason`` carries Core's stable code (for example
    ``EVALUATION_CAP_REACHED``), ``status_code`` the HTTP status and
    ``upgrade_url`` the billing link when Core sends one.

    Supports two calling conventions:

    Hook-level (3 positional args):
        GovernanceBlockedError(verdict_str, reason, identifier)
        e.g. GovernanceBlockedError("block", "Blocked by policy", "https://api.example.com")

    SDK-level (keyword args):
        GovernanceBlockedError(reason, policy_id=..., risk_score=...)
    """

    def __init__(
        self,
        verdict_or_reason: str,
        reason_or_policy_id: str | None = None,
        identifier_or_risk_score: str | float | None = None,
        policy_id: str | None = None,
        risk_score: float | None = None,
    ) -> None:
        from openbox_langgraph.types import Verdict  # lazy to avoid circular

        self.refusal_reason: str | None = None
        self.status_code: int | None = None
        self.upgrade_url: str | None = None
        _HOOK_VERDICTS = ("block", "halt", "require_approval", "stop")
        is_hook_call = verdict_or_reason in _HOOK_VERDICTS

        if is_hook_call:
            # GovernanceBlockedError(verdict, reason, identifier)
            self.verdict = Verdict.from_string(verdict_or_reason).value
            reason = reason_or_policy_id or verdict_or_reason
            self.identifier = (
                str(identifier_or_risk_score) if isinstance(identifier_or_risk_score, str) else ""
            )
            self.policy_id = policy_id
            self.risk_score = risk_score
            super().__init__(reason)
        else:
            # GovernanceBlockedError(reason, policy_id?, risk_score?)
            self.verdict = "block"
            self.identifier = ""
            self.policy_id = (
                reason_or_policy_id if isinstance(reason_or_policy_id, str) else policy_id
            )
            self.risk_score = (
                identifier_or_risk_score
                if isinstance(identifier_or_risk_score, (int, float))
                else risk_score
            )
            super().__init__(verdict_or_reason)


class GovernanceAuthRefusedError(GovernanceBlockedError, OpenBoxAuthError):
    """Core refused the credentials (HTTP 401/403).

    A refusal, so it blocks like any ``GovernanceBlockedError``; it is also the
    ``OpenBoxAuthError`` callers caught for a rejected key before refusals existed.
    """


class GovernanceSigningRefusedError(GovernanceAuthRefusedError, OpenBoxSigningError):
    """A 401/403 refusal of a signed identity; ``reason_code`` is Core's reason."""

    def __init__(self, message: str, reason_code: str | None = None) -> None:
        super().__init__(message)
        self.reason_code = reason_code


class GovernanceHaltError(OpenBoxError):
    """Raised when governance returns a HALT verdict (workflow-level stop)."""

    verdict = "halt"

    def __init__(
        self,
        reason: str,
        *,
        identifier: str = "",
        policy_id: str | None = None,
        risk_score: float | None = None,
    ) -> None:
        super().__init__(reason)
        self.identifier = identifier
        self.policy_id = policy_id
        self.risk_score = risk_score


class GuardrailsValidationError(OpenBoxError):
    """Raised when guardrails validation fails."""

    def __init__(self, reasons: list[str]) -> None:
        msg = f"Guardrails validation failed: {'; '.join(reasons)}"
        super().__init__(msg)
        self.reasons = reasons


class ApprovalExpiredError(OpenBoxError):
    """Raised when the HITL approval window has expired."""


class ApprovalRejectedError(OpenBoxError):
    """Raised when the HITL approval is explicitly rejected."""


class ApprovalTimeoutError(OpenBoxError):
    """Raised when HITL polling exceeds max_wait_ms."""

    def __init__(self, max_wait_ms: int | float) -> None:
        super().__init__(f"HITL approval timed out after {max_wait_ms}ms")
        self.max_wait_ms = max_wait_ms
