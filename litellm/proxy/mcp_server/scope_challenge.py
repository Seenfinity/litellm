"""Keep upstream scope challenges ahead of Streamable HTTP response headers."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final, TypeVar

from pydantic import TypeAdapter, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import Message, Send

from litellm.proxy.mcp_server.exceptions import MCPUpstreamAuthError

if TYPE_CHECKING:
    from mcp.server.context import CallNext, HandlerResult, ServerRequestContext

_T = TypeVar("_T")
_HEADER_TIMEOUT: Final = 30.0
SCOPE_RESPONSE_KEY: Final = "litellm.mcp.scope_response"
_REQUEST: Final = TypeAdapter[dict[str, object]](dict[str, object])


LISTING_METHODS: Final = frozenset({"tools/list", "prompts/list", "resources/list", "resources/templates/list"})


def _request_method(body: bytes) -> object:
    try:
        return _REQUEST.validate_json(body).get("method")
    except ValidationError:
        return None


def is_tool_call_request(body: bytes) -> bool:
    return _request_method(body) == "tools/call"


def is_listing_request(body: bytes) -> bool:
    method: Final = _request_method(body)
    return isinstance(method, str) and method in LISTING_METHODS


HEADER_DEADLINE_KEY: Final = "litellm.mcp.header_deadline"


class MCPSessionLock(asyncio.Lock):
    """Track extra lock time caused by extending the original header guard."""

    _released: float = 0.0
    active_deadline: MCPHeaderDeadline | None = None

    def extra_time(self) -> float:
        if self.active_deadline is None:
            return self._released
        return self._released + self.active_deadline.extra_time()

    def release(self) -> None:
        if self.active_deadline is not None:
            self.active_deadline.released()
        self._released = self.extra_time()
        self.active_deadline = None
        super().release()


class MCPHeaderDeadline:
    """Keep the initial header guard until upstream work needs a longer wait."""

    def __init__(self) -> None:
        self._baseline = asyncio.get_running_loop().time() + _HEADER_TIMEOUT
        self._upstream = 0.0
        self._finished_at: float | None = None
        self._done: asyncio.Future[None] | None = None
        self._queued: MCPSessionLock | None = None
        self._previous = 0.0

    @property
    def end(self) -> float:
        if self._queued is not None:
            return self._baseline + (self._queued.extra_time() - self._previous)
        return max(self._baseline, self._upstream)

    def _held_until(self) -> float:
        # Early headers already allowed the body to stream on the old path.
        # Late headers would have triggered cancellation, freeing the lock.
        if self._finished_at is not None and self._finished_at <= self._baseline:
            return self._baseline
        return self._upstream

    def extra_time(self) -> float:
        now: Final = asyncio.get_running_loop().time()
        return max(0.0, min(now, self._held_until()) - self._baseline)

    def extend(self, timeout: float, *, listing: bool = False) -> None:
        now: Final = asyncio.get_running_loop().time()
        if self._finished_at is not None or now >= self.end:
            return
        if timeout <= 0 or not math.isfinite(now + timeout):
            return
        if self._upstream and not listing:
            return
        self._upstream = max(self._upstream, now + timeout)

    def queued(self, lock: MCPSessionLock) -> None:
        self._queued = lock
        self._previous = lock.extra_time()

    def acquired(self) -> None:
        # Exclude only time spent queued behind an extended request.
        self._baseline = self.end
        self._queued = None

    def released(self) -> None:
        if self._done is not None:
            self._done.set_result(None)

    async def wait(self, ready: asyncio.Future[_T]) -> _T:
        loop: Final = asyncio.get_running_loop()
        initial: Final = self._baseline
        try:
            return await asyncio.wait_for(asyncio.shield(ready), timeout=max(0.0, initial - loop.time()))
        except asyncio.TimeoutError:
            if self.end <= initial:
                raise
            while not ready.done():
                deadline = self.end
                now = loop.time()
                remaining = deadline - now
                if remaining <= 0:
                    raise
                owner = self._queued.active_deadline if self._queued is not None else None
                if owner is not None and owner._baseline <= now < owner._held_until():
                    # The clock is paused. Sleep until the holder finishes instead of polling.
                    if owner._done is None:
                        owner._done = loop.create_future()
                    await asyncio.wait(
                        {owner._done, ready}, timeout=owner._upstream - now, return_when=asyncio.FIRST_COMPLETED
                    )
                else:
                    await asyncio.wait({ready}, timeout=remaining)
            return ready.result()
        finally:
            self._finished_at = loop.time()


def header_deadline(scope: Mapping[str, object]) -> MCPHeaderDeadline | None:
    value: Final = scope.get(HEADER_DEADLINE_KEY)
    return value if isinstance(value, MCPHeaderDeadline) else None


class OAuthScopeResponse:
    def __init__(self, send: Send, base_url: str, request_path: str | None, reauthorize_as: str | None = None) -> None:
        self._send = send
        self._base_url = base_url
        self._request_path = request_path
        self._reauthorize_as = reauthorize_as
        self._ready = asyncio.Event()
        self._lock = asyncio.Lock()
        self._challenge: MCPUpstreamAuthError | None = None
        self._closed = False

    @property
    def pending(self) -> bool:
        return not self._ready.is_set()

    def allow(self) -> None:
        self._ready.set()

    def deny(self, error: MCPUpstreamAuthError) -> None:
        if self._is_gateway_challenge(error):
            self._refuse(error)

    @staticmethod
    def _is_gateway_challenge(error: MCPUpstreamAuthError) -> bool:
        if error.status_code == 401:
            return error.managed_reauth or error.local_challenge
        if error.status_code == 403:
            return error.required_scope is not None
        return False

    def deny_reauth(self) -> None:
        if self._reauthorize_as is not None:
            self._refuse(
                MCPUpstreamAuthError(
                    status_code=401,
                    www_authenticate=None,
                    server_name=self._reauthorize_as,
                    managed_reauth=True,
                )
            )

    def _refuse(self, error: MCPUpstreamAuthError) -> None:
        if self.pending:
            self._challenge = (
                MCPUpstreamAuthError(
                    status_code=error.status_code,
                    www_authenticate=error.www_authenticate,
                    server_name=self._reauthorize_as,
                    required_scope=error.required_scope,
                    server_id=error.server_id,
                    public_detail=error.public_detail,
                    managed_reauth=error.managed_reauth,
                )
                if self._reauthorize_as is not None and error.managed_reauth
                else error
            )
            self._ready.set()

    async def __call__(self, message: Message) -> None:
        async with self._lock:
            if self._closed:
                return
            try:
                if message["type"] == "http.response.start":
                    if message["status"] != 200:
                        self.allow()
                    await self._ready.wait()
                    if self._challenge is not None:
                        error: Final = self._challenge.to_http_exception(self._base_url, self._request_path)
                        response: Final = JSONResponse(
                            status_code=error.status_code, content={"detail": error.detail}, headers=error.headers
                        )
                        self._closed = True
                        await self._send(
                            {
                                "type": "http.response.start",
                                "status": response.status_code,
                                "headers": response.raw_headers,
                            }
                        )
                        await self._send({"type": "http.response.body", "body": bytes(response.body)})
                        return
                await self._send(message)
            except BaseException:
                self._closed = True
                raise


def scope_response_from_request(request: object) -> OAuthScopeResponse | None:
    if not isinstance(request, Request):
        return None
    response: Final = request.scope.get(SCOPE_RESPONSE_KEY)
    return response if isinstance(response, OAuthScopeResponse) else None


async def finish_scope_response(context: ServerRequestContext[object, object], call_next: CallNext) -> HandlerResult:
    response: Final = scope_response_from_request(context.request)
    try:
        return await call_next(context)
    finally:
        if response is not None:
            response.allow()
