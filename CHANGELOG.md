# Changelog

## 1.3.0

- Require `openbox-sdk-python>=1.5.0` (the release with refusals, outage
  retries and strict verdict parsing). The default handler evaluates through it,
  so the refusal, retry, fail-open logging and verdict rules below hold there
  only with that release.
- Enforce the user-prompt `SignalReceived` and `WorkflowStarted` verdicts before
  the graph runs. BLOCK/HALT stop the turn; REQUIRE_APPROVAL waits with no node,
  tool, file or LLM call, and an approval resumes the same turn once. Rejection,
  expiry and a failed wait stop it. A pre-screen stop now raises even when
  `send_chain_end_event` is off, and its closing event can no longer replace it.
  The prompt is read from multimodal content blocks too; with no human text
  (custom state, `Command(resume=...)`), `SignalReceived` carries the input or
  the resume value instead of being skipped. A resume no longer crashes.
- An approval wait (entry events, consumer-governed events, tools and hooks) ends
  when the approval does: at its `approval_expiration_time`, moved by any poll that
  reports a later one, with `ApprovalExpiredError` when no decision came. Before,
  a wait re-polled forever while the approval endpoint was down. New optional
  `hitl.max_wait_ms` hard cap (`ApprovalTimeoutError`); without a cap or an expiry
  from Core, 300 s. Either way the operation never runs. Failed polls log at ERROR.
- An approval poll that answers allow is approved even when it also reports the
  approval as expired (PROD-1246, as the base SDK). Core sends the approval's
  expiry with every answer and the wait wakes at it, so an approval given in the
  last poll interval used to end as `ApprovalExpiredError`.
- `hitl.enabled` is honoured. With `False`, a `REQUIRE_APPROVAL` is rejected at
  once without polling and the operation never runs, as in the CrewAI and Mastra
  SDKs; before, the flag was ignored and every approval was waited on. The default
  stays `True` (the README wrongly said `False`).
- A stop raised by WorkflowStarted's own evaluation (a refusal, a malformed answer,
  an outage under `fail_closed`) now closes the run.
- `is_hitl_applicable("graph_root_start")` now returns True: a REQUIRE_APPROVAL
  on an entry event waits for a decision instead of raising
  `GovernanceBlockedError`.
- A turn stopped before its graph ran is closed with `WorkflowFailed`, as the
  base SDK and the other framework SDKs close a stopped run, so Core records the
  session as failed, blocked or halted instead of completed. Its `error` is
  `{type, message}`, which Core accepts. If Core cannot take it, a WARNING is
  logged, never the fail-open alarm: no action ran.
- Give hooks inside a tool the same `activity_input` list as the tool's
  ActivityStarted (`[args]` plus the `__openbox` sentinel), on the callback,
  ToolNode-binding and trace-fallback paths, so an `activity_input[0]` rule
  no longer blocks a permitted tool through its own file/HTTP/DB hooks.
- Handlers with an injected client (and subagent-gated handlers) hold each tool
  until its `ToolStarted` verdict is enforced: a pending approval or a refusal
  no longer lets the tool run first. A sync tool invoked outside a `ToolNode`
  keeps after-the-fact enforcement (logged at WARNING).
- Block on Core refusals (401/402/403 or `refusal: true`, the boolean or the
  string "true") regardless of `on_api_error`, without retrying, on both
  transports. A 401/403 refusal is also still an `OpenBoxAuthError` (an
  `OpenBoxSigningError` with `reason_code` for a rejected signature). Retry
  outages through the base SDK's helper: the first attempt keeps the full
  timeout, every attempt of one evaluation shares one `Idempotency-Key` and
  `X-Request-ID`, and a non-httpx error fails closed without a retry. Log every
  fail-open at ERROR with Core's status and message.
- A 2xx evaluate response with no valid verdict blocks under every
  `on_api_error`, logged at ERROR. The verdict is read exactly, by the base SDK's
  parser: only the five lowercase values Core sends; anything else (null, empty,
  padded, another case, an alias, not a JSON object, not JSON) is malformed. The
  v1.0 `action` field is read only when `verdict` is absent. On the approval route
  a missing decision still means pending. An invalid
  governance event (`ContractError`) blocks, logged at ERROR, instead of being
  dropped. A failure to obtain or attach credentials blocks in every mode.

## 1.2.0

- Resume approved tools and operation hooks in place, preserving their activity IDs
  and graph state instead of replaying the entire graph from its original input.
- Handle repeated approval requests through invocation and streaming entry points.
  Share each decision between sync and async callbacks for the same evaluation.
- Cancel pending sync-tool waits when their turn ends, preventing a late approval
  from executing an abandoned tool. Fail closed for sync waits on the event loop.

## 1.1.0

- Upgrade `openbox-sdk-python` to `>=1.4.0` for IAM v3 workload identity. Keep
  `openbox-langchain-sdk-python` at `>=1.0.0` (locked to 1.0.0).
- Update locked AnyIO to 4.14.2 and urllib3 to 2.8.0 in the SDK and demo, plus
  pyasn1 to 0.6.4 in the demo, to address Trivy's critical/high findings.
- Add `workload_private_key` to initialization, graph creation, runtime creation,
  and standalone governance clients, with framework/global environment support
  during initialization and runtime creation.
- Delegate workload bootstrap, token exchange, caching, and refresh to the base
  SDK. Reuse the handler's runtime client for validation, sync/raw evaluation,
  and approval polling alongside callbacks and operation hooks.
- Preserve authentication, signing, and bootstrap/configuration errors under
  fail-open policies. Export `OpenBoxSigningError` with Core's `reason_code`.
- Preserve legacy DID/API-key configuration and the base SDK's explicit
  no-workload-authority fallback for rolling upgrades.

## 0.3.0

Migrates the SDK onto the shared `openbox-sdk-python` (`openbox_core`) governance
core. The public API (classes, functions, `initialize()` signature, DID signing)
is preserved; the changes below are internal rewiring plus a small, deliberate
set of wire and semantic changes, each regression-gated by a reproducible
golden-payload oracle.

### Changed — wire protocol (lifecycle events)

- Lifecycle events (`SignalReceived`, `WorkflowStarted`/`Completed`,
  `LLMStarted`/`Completed`, `ToolStarted`/`Completed`) now serialize through the
  shared `openbox_core` `EventEnvelope` + strict gate instead of hand-built
  request bodies. The wire body is byte-identical to before **except** three
  compatibility-noise fields the base envelope omits by construction and no
  longer sends for lifecycle events: `hook_trigger: false`, `spans: []`,
  `span_count: 0`. Core treats an absent `hook_trigger` as `false`; this is the
  same envelope format the Temporal SDK already ships to Core.
- Lifecycle-event requests now carry the base SDK's `User-Agent`; hook-triggered
  requests keep `OpenBox-LangGraph-SDK/<version>`.

### Changed — semantics

- **Approval parsing is action-first and strict.** When both are present the
  `action` field now wins over `verdict` (was verdict-first). An unknown or
  empty approval response resolves to *pending* (keeps polling) — never an
  implicit approve. The previous lenient "unknown → allow" fallback at the
  human-approval boundary is removed.
- **Hook-level HITL approval retry now runs governed.** After an approval is
  granted, the pending abort state is cleared on both the base and legacy stores
  before the graph re-invokes. Previously the stale abort flag re-blocked the
  approved retry (`clear_activity_abort` had no caller) — a genuine bug, now
  fixed.
- **Fail-open is precise.** A governance transport/parse failure surfaces as
  "no verdict" (fail-open, unchanged) only for a genuine client-synthesized
  fallback; a real blocking verdict that happens to carry `fallback_used: true`
  still enforces.
- Expired-approval-before-allow ordering is unchanged (an expired approval
  raises even when allow-shaped).

### Added

- **`use_core_instrumentation`** config flag (default `False`). When enabled,
  covered hook families (`http`, `dbapi`, `asyncpg`, `sqlalchemy`, `file`) are
  governed through the shared `openbox_core` hook runtime while uncovered
  families (`urllib`, `urllib3`, `redis`, `mongo`) stay on the legacy hooks —
  each operation governed exactly once. Approval on this path is raise-only and
  never blocks the event loop. Per-family flips (making the core runtime the
  default for a family) remain follow-up work.
- `openbox_langgraph.__version__`.
- `multi_agent_session_id` config/handler option (distinct from `session_id`).
- Dependency on `openbox-sdk-python` (the shared governance core).

### Preserved (regression-gated)

DID request signing (byte-identical `X-OpenBox-Agent-*` headers), the
`(activity_id, event_type)` de-dup, transient-failure PII redaction, the
public `client=` injection seam, and every public class/function signature.
