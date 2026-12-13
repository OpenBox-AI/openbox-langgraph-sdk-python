"""Hold each tool body until the stream consumer has governed its ToolStarted.

A handler with no activity bridge (an injected client, or a subagent-gated
handler) governs tool starts from its ``astream_events`` consumer. That stream
has no backpressure: the graph keeps running while the consumer waits on Core,
so without a hold a tool whose start is pending approval, or refused, has
already run by the time its verdict is enforced. ``ToolStartGate`` parks
``on_tool_start`` until the consumer releases that run.

The hold only works on the async callback manager, where LangChain gathers the
event-stream handler (which emits the event the consumer needs) alongside this
one. Its sync manager runs every sync handler before any async one, so a hold
there would wait for an event that has not been emitted. LangGraph's ToolNode
sends sync ``@tool`` functions down that sync path, so
``route_sync_tools_through_async_callbacks`` gives them an async body first.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.runnables.config import run_in_executor
from langchain_core.tools import StructuredTool, Tool

from openbox_langgraph.errors import GovernanceBlockedError

_logger = logging.getLogger(__name__)

_ROUTED_MARK = "_openbox_async_tool_callbacks"


class ToolStartGate(AsyncCallbackHandler):
    """Holds every ``on_tool_start`` of one turn until :meth:`release` names its run.

    Built on the consumer's event loop; every method runs there. ``run_inline``
    stays False so the event-stream handler is gathered with it, not queued
    behind it, and ``raise_error`` makes a stop fail the tool before its body.
    """

    raise_error = True
    run_inline = False

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._released: dict[str, BaseException | None] = {}
        self._waiting: dict[str, asyncio.Future[None]] = {}
        self._closed = False

    # Only tool events matter here.
    @property
    def ignore_llm(self) -> bool:
        return True

    @property
    def ignore_chat_model(self) -> bool:
        return True

    @property
    def ignore_chain(self) -> bool:
        return True

    @property
    def ignore_retriever(self) -> bool:
        return True

    @property
    def ignore_retry(self) -> bool:
        return True

    @property
    def ignore_custom_event(self) -> bool:
        return True

    def release(self, run_id: str, error: BaseException | None = None) -> None:
        """Let the tool run, or fail it when enforcing its start stopped the turn."""
        stop = None if error is None else GovernanceBlockedError(f"Tool start not allowed: {error}")
        waiter = self._waiting.pop(run_id, None)
        if waiter is None:
            self._released[run_id] = stop
        elif not waiter.done():
            if stop is None:
                waiter.set_result(None)
            else:
                waiter.set_exception(stop)

    def close(self) -> None:
        """The turn is over: fail every tool still waiting, and any that starts later."""
        self._closed = True
        for waiter in self._waiting.values():
            if not waiter.done():
                waiter.set_exception(_turn_ended())
        self._waiting.clear()

    async def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, *, run_id: UUID, **kwargs: Any
    ) -> None:
        if asyncio.get_running_loop() is not self._loop:
            # ponytail: the sync callback manager (a sync tool invoked outside
            # ToolNode) runs this on a private loop after nothing has been
            # emitted; waiting would hang and a raise is swallowed there. That
            # corner keeps after-the-fact enforcement.
            _logger.warning(
                "[OpenBox] tool run %s started outside the async callback manager; "
                "its start verdict is enforced after it runs",
                run_id,
            )
            return
        key = str(run_id)
        if key in self._released:
            stop = self._released.pop(key)
        elif self._closed:
            stop = _turn_ended()
        else:
            waiter = self._waiting[key] = self._loop.create_future()
            await waiter
            return
        if stop is not None:
            raise stop


def route_sync_tools_through_async_callbacks(tool_nodes: list[Any]) -> None:
    """Give each ToolNode's sync ``StructuredTool``/``Tool`` an async body per call.

    ``StructuredTool.ainvoke`` without a coroutine runs ``invoke`` on a thread,
    i.e. the sync callback manager, where ``ToolStartGate`` cannot hold. With
    an async body the call goes through ``arun`` and the async manager; the
    body still runs ``func`` on a thread, exactly as before. The tool object is
    copied per call, never changed. Idempotent per ToolNode; a ToolNode with
    only a user's sync wrapper is left alone, since LangGraph routes async
    calls through that sync wrapper.
    """
    for tool_node in tool_nodes:
        if getattr(tool_node, _ROUTED_MARK, False):
            continue
        existing_sync = getattr(tool_node, "_wrap_tool_call", None)
        existing_async = getattr(tool_node, "_awrap_tool_call", None)
        if existing_sync is not None and existing_async is None:
            continue

        async def routed(request: Any, execute: Any, _inner: Any = existing_async) -> Any:
            request = _with_async_body(request)
            if _inner is not None:
                return await _inner(request, execute)
            return await execute(request)

        tool_node._awrap_tool_call = routed
        setattr(tool_node, _ROUTED_MARK, True)


def _with_async_body(request: Any) -> Any:
    tool = getattr(request, "tool", None)
    if not isinstance(tool, (StructuredTool, Tool)) or tool.coroutine is not None:
        return request
    func = tool.func
    if func is None:
        return request

    # wraps() keeps func's signature, so LangChain still injects `config`/`callbacks`.
    @functools.wraps(func)
    async def body(*args: Any, **kwargs: Any) -> Any:
        return await run_in_executor(None, func, *args, **kwargs)

    return request.override(tool=tool.model_copy(update={"coroutine": body}))


def _turn_ended() -> GovernanceBlockedError:
    return GovernanceBlockedError("The governed turn ended before this tool start was evaluated")
