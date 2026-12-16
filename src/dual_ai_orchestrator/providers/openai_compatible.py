"""Real OpenAI-compatible HTTP provider adapter (live backend).

Unlike the :mod:`kiro` / :mod:`openai` / :mod:`claude` *skeletons* (which raise
:class:`ProviderNotWiredError`), this adapter actually drives a model over an
OpenAI-compatible ``/chat/completions`` endpoint. It is used to wire the system
to real backends such as the freemodel.dev relay.

Design constraints honoured here (R4.6 / R20.3 / R20.4):

* **No third-party SDK.** Transport uses only the Python standard library
  (:mod:`urllib`). Importing this module never requires ``openai`` / ``anthropic``
  to be installed, so the control plane stays SDK-free and the
  "providers import no real SDK" contract holds.
* **Injectable transport.** :class:`OpenAICompatibleAdapter` takes a ``transport``
  callable so unit tests run fully offline and deterministically; the default
  transport performs a real HTTP POST.
* **Secret hygiene.** API keys are passed in (typically loaded from environment
  via :mod:`dual_ai_orchestrator.providers.freemodel`); they are never logged and
  never written to the event stream. ``Completion.raw`` records only usage /
  model metadata, never the key.

The OpenAI chat-completions protocol is inherently stateless per request (no
server-side memory unless prior turns are resent), so a memoryless Verifier
review (``stateless=True``) is satisfied by construction: each :meth:`invoke`
sends only the current prompt.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable

from dual_ai_orchestrator.providers.interface import (
    Capability,
    Completion,
    ProviderHealth,
    Prompt,
    Role,
)

__all__ = [
    "OpenAICompatibleAdapter",
    "ProviderInvocationError",
    "Transport",
    "urllib_transport",
    "DEFAULT_OPENAI_COMPATIBLE_CAPABILITIES",
]

#: A transport maps a request to ``(status_code, response_bytes)`` and must never
#: depend on a third-party SDK. Injected so tests run offline.
Transport = Callable[[str, dict, bytes, float], "tuple[int, bytes]"]

#: Capabilities a modern OpenAI-compatible chat model advertises. Includes
#: STATELESS_SESSION so it can serve the memoryless Verifier role (R3.5 / R30).
DEFAULT_OPENAI_COMPATIBLE_CAPABILITIES: frozenset[Capability] = frozenset(
    {
        Capability.LONG_CONTEXT,
        Capability.STATELESS_SESSION,
        Capability.TOOL_USE,
        Capability.STRUCTURED_OUTPUT,
        Capability.VISION,
    }
)


class ProviderInvocationError(RuntimeError):
    """Raised when a live invocation fails after retries and key failover.

    Carries the final HTTP status (if any) so the control plane's recovery
    strategy can classify the fault (auth vs transient vs unavailable).
    """

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def urllib_transport(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, bytes]:
    """Default transport: a real HTTP POST using only the standard library.

    Imported lazily so module import never touches the network stack until a
    real call is made. Returns ``(status, body)`` for both success and HTTP
    error responses; raises only for genuine transport failures (DNS, timeout,
    connection reset) which the caller maps to a transient fault.
    """
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:  # 4xx / 5xx still carry a body
        return exc.code, exc.read()
    except urllib.error.URLError as exc:  # DNS / timeout / connection failure
        raise ProviderInvocationError(f"transport error: {exc.reason}") from exc


@dataclass
class OpenAICompatibleAdapter:
    """A live adapter over an OpenAI-compatible ``/chat/completions`` endpoint.

    Parameters
    ----------
    name:
        Adapter name surfaced to logs / Completion.provider_name.
    model:
        Model id to request (e.g. ``"gpt-5.5"``).
    api_key:
        Primary API key (loaded from env; never logged).
    base_url:
        API root including ``/v1`` (no trailing slash needed).
    backup_api_key:
        Optional fallback key used once if the primary key is rejected (401/403).
    timeout:
        Per-request timeout in seconds.
    max_retries:
        Retries for transient faults (429 / 5xx / transport error) with backoff.
    temperature:
        Optional sampling temperature; omitted from the request when ``None``.
    provided_capabilities:
        Advertised capabilities for configuration-time validation (R20.5).
    transport:
        Injectable request transport (defaults to a real urllib POST).
    sleep:
        Injectable sleep for deterministic backoff in tests.
    """

    name: str
    model: str
    api_key: str
    base_url: str = "https://api.freemodel.dev/v1"
    backup_api_key: str | None = None
    timeout: float = 60.0
    max_retries: int = 2
    temperature: float | None = None
    provided_capabilities: frozenset[Capability] = field(
        default_factory=lambda: DEFAULT_OPENAI_COMPATIBLE_CAPABILITIES
    )
    transport: Transport = urllib_transport
    sleep: Callable[[float], None] = time.sleep

    # -- capability negotiation (R20.5 / R3.6) --------------------------------
    def capabilities(self) -> set[Capability]:
        return set(self.provided_capabilities)

    # -- request shaping ------------------------------------------------------
    def _endpoint(self, path: str) -> str:
        return f"{self.base_url.rstrip('/')}/{path.lstrip('/')}"

    def _build_messages(self, prompt: Prompt | str) -> list[dict]:
        """Map a unified :class:`Prompt` onto OpenAI chat messages.

        The structured ``context`` (project / constitution / decision request /
        verifier package) is appended to the user turn as a fenced JSON block so
        the model receives it verbatim and deterministically.
        """
        if isinstance(prompt, str):
            return [{"role": "user", "content": prompt}]

        messages: list[dict] = []
        if prompt.system:
            messages.append({"role": "system", "content": prompt.system})
        user_content = prompt.user or ""
        if prompt.context:
            ctx = json.dumps(prompt.context, ensure_ascii=False, sort_keys=True, default=str)
            user_content = (
                f"{user_content}\n\n以下是结构化上下文(JSON):\n```json\n{ctx}\n```"
            )
        messages.append({"role": "user", "content": user_content})
        return messages

    def _headers(self, api_key: str) -> dict:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    # -- core invocation ------------------------------------------------------
    def invoke(
        self,
        role: Role | str,
        prompt: Prompt | str,
        *,
        stateless: bool = False,
    ) -> Completion:
        """Call the model once and return a unified :class:`Completion` (R20.2).

        Retries transient faults (429 / 5xx / transport error) with linear
        backoff up to ``max_retries``; on an auth rejection (401/403) it retries
        once with ``backup_api_key`` if configured. Raises
        :class:`ProviderInvocationError` when all attempts fail.
        """
        payload: dict = {"model": self.model, "messages": self._build_messages(prompt)}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        url = self._endpoint("chat/completions")

        keys = [self.api_key] + ([self.backup_api_key] if self.backup_api_key else [])
        last_error = "unknown error"
        last_status: int | None = None

        for key in keys:
            for attempt in range(self.max_retries + 1):
                try:
                    status, raw = self.transport(url, self._headers(key), body, self.timeout)
                except ProviderInvocationError as exc:  # transport failure -> transient
                    last_error, last_status = str(exc), None
                    self._backoff(attempt)
                    continue

                if status == 200:
                    return self._parse_completion(role, raw, stateless)

                last_status = status
                last_error = self._error_text(raw, status)

                if status in (401, 403):
                    break  # key rejected -> try the next key (backup), no retry
                if status == 429 or 500 <= status < 600:
                    self._backoff(attempt)
                    continue
                # other 4xx (e.g. 400 bad request) are not retryable
                raise ProviderInvocationError(
                    f"{self.name}: request failed ({status}): {last_error}", status=status
                )

        raise ProviderInvocationError(
            f"{self.name}: invocation failed after retries/failover: {last_error}",
            status=last_status,
        )

    def _backoff(self, attempt: int) -> None:
        # linear backoff: 0.5s, 1.0s, 1.5s ...; deterministic & test-injectable.
        self.sleep(0.5 * (attempt + 1))

    def _parse_completion(self, role: Role | str, raw: bytes, stateless: bool) -> Completion:
        try:
            data = json.loads(raw.decode("utf-8"))
            text = data["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError, UnicodeDecodeError) as exc:
            raise ProviderInvocationError(
                f"{self.name}: malformed completion response: {exc}"
            ) from exc
        # Record only non-secret metadata in raw.
        meta = {
            "model": data.get("model", self.model),
            "usage": data.get("usage", {}),
            "finish_reason": (data.get("choices") or [{}])[0].get("finish_reason"),
        }
        return Completion(
            role=Role(role) if isinstance(role, str) else role,
            text=text or "",
            stateless=stateless,
            provider_name=self.name,
            raw=meta,
        )

    @staticmethod
    def _error_text(raw: bytes, status: int) -> str:
        try:
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, dict):
                err = data.get("error")
                if isinstance(err, dict):
                    return str(err.get("message") or err)
                if err:
                    return str(err)
            return raw.decode("utf-8")[:200]
        except (json.JSONDecodeError, UnicodeDecodeError):
            return f"HTTP {status}"

    # -- streaming invocation (yields text chunks as they arrive) ------------
    def stream_invoke(
        self,
        role: Role | str,
        prompt: Prompt | str,
        *,
        stateless: bool = False,
    ):
        """Yield text chunks from a *streaming* chat completion.

        Unlike :meth:`invoke` (which waits for the full response), this method
        opens a ``stream=true`` request and yields each content delta as it
        arrives, so callers can display tokens one-by-one in real time.

        Streaming is inherently non-retryable (you cannot replay a stream
        mid-flight), so transient failures propagate immediately rather than
        being silently retried.
        """
        import urllib.error
        import urllib.request

        payload: dict = {
            "model": self.model,
            "messages": self._build_messages(prompt),
            "stream": True,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        url = self._endpoint("chat/completions")

        req = urllib.request.Request(
            url, data=body, headers=self._headers(self.api_key), method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if resp.status != 200:
                    raise ProviderInvocationError(
                        f"{self.name}: stream failed ({resp.status}): {self._error_text(resp.read(), resp.status)}",
                        status=resp.status,
                    )
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data_str)
                        choices = chunk.get("choices") or []
                        delta = choices[0].get("delta", {}) if choices else {}
                        content = delta.get("content", "") or delta.get("reasoning_content", "")
                        if content:
                            yield content
                    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                        continue
        except urllib.error.HTTPError as exc:
            raise ProviderInvocationError(
                f"{self.name}: stream HTTP {exc.code}", status=exc.code
            ) from exc
        except ProviderInvocationError:
            raise
        except Exception as exc:
            raise ProviderInvocationError(
                f"{self.name}: stream error: {exc}"
            ) from exc

    # -- tool-using invocation (function-calling loop) -----------------------
    def tool_loop_invoke(
        self,
        messages: list[dict],
        tools: list[dict],
        *,
        max_turns: int = 12,
        on_event: "Callable[[dict], None] | None" = None,
        on_tool_call: "Callable[[str, dict], str | None] | None" = None,
    ) -> str:
        """Run a tool-using conversation loop (OpenAI function-calling pattern).

        Sends *messages* + *tools* to the model.  If the model returns
        ``tool_calls`` the tools are executed and their results fed back;
        this repeats until the model produces a final text response (or
        *max_turns* is exhausted).

        Parameters
        ----------
        messages:
            Chat messages in OpenAI format (``role`` / ``content``, plus
            optional ``tool_calls`` / ``tool_call_id`` for tool turns).
        tools:
            Tool definitions in OpenAI function-calling format.
        max_turns:
            Hard cap on tool-calling round-trips before forcing a text answer.
        on_event:
            Optional callback for progress events. Called with dicts like
            ``{"type":"tool_call","name":"read_file","args":{...}}`` and
            ``{"type":"tool_result","name":"read_file","result":"..."}``.
        on_tool_call:
            Optional interceptor ``(name, args) -> str | None``. When it returns
            a string that string is used as the tool result (the default registry
            is bypassed), letting the caller handle a tool itself — e.g. route a
            ``request_decision`` through the Supervisor and feed the verdict back
            into the conversation. Returning ``None`` defers to ``execute_tool``.

        Returns
        -------
        str
            The final text response from the model.

        Raises
        ------
        ProviderInvocationError
            On API failure, or if *max_turns* is hit without a text answer.
        """
        from dual_ai_orchestrator.cognitive_plane.tools import execute_tool

        current = list(messages)  # don't mutate caller's list
        for _turn in range(max_turns):
            # Stream this turn so callers see the model's text token-by-token
            # (on_event "text_delta"); tool_calls are assembled from the stream.
            msg, finish = self._stream_one_turn(current, tools, on_event)

            # -- if there are tool calls, execute them ---
            tool_calls = msg.get("tool_calls") or []
            if tool_calls and finish in ("tool_calls", "stop", None, ""):
                # append the assistant message (with tool_calls)
                current.append(msg)
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    name = fn.get("name", "")
                    try:
                        args = json.loads(fn.get("arguments", "{}") or "{}")
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                    if on_event:
                        on_event({"type": "tool_call", "name": name, "args": args})
                    # A caller-supplied interceptor may *handle* a tool itself
                    # (e.g. route a decision request through the Supervisor and
                    # feed the verdict back) by returning a string; returning
                    # None defers to the default tool registry.
                    result = None
                    if on_tool_call is not None:
                        result = on_tool_call(name, args)
                    if result is None:
                        result = execute_tool(name, args)
                    if on_event:
                        on_event({"type": "tool_result", "name": name, "result": result})
                    current.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id", "unknown"),
                        "content": result,
                    })
                continue  # loop again with tool results

            # -- text response (no more tool calls) ---
            content = msg.get("content") or ""
            return content or "(模型返回了空内容)"

        raise ProviderInvocationError(
            f"{self.name}: exceeded max tool turns ({max_turns}) without final answer"
        )

    def _stream_one_turn(self, messages, tools, on_event):
        """Run one streaming chat turn; return ``(assistant_message, finish_reason)``.

        Emits ``{"type":"text_delta","text":...}`` via *on_event* as content
        arrives so the UI can render token-by-token. Tool-call fragments are
        accumulated across deltas into a complete ``tool_calls`` list. Retries
        transient failures (relay 503 / timeout / dropped connection) a few times
        before falling back to a single blocking request.
        """
        import json as _json
        import time as _time
        import urllib.request

        payload: dict = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": True,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        body = _json.dumps(payload, ensure_ascii=False).encode("utf-8")
        url = self._endpoint("chat/completions")

        last_exc: Exception | None = None
        for _attempt in range(3):
            content_parts: list[str] = []
            tool_calls: dict[int, dict] = {}
            finish = ""
            try:
                req = urllib.request.Request(
                    url, data=body, headers=self._headers(self.api_key), method="POST"
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    if resp.status != 200:
                        raise ProviderInvocationError(
                            f"{self.name}: stream tool turn failed ({resp.status})",
                            status=resp.status,
                        )
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = _json.loads(data_str)
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            ch0 = choices[0]
                            delta = ch0.get("delta", {}) or {}
                            if ch0.get("finish_reason"):
                                finish = ch0["finish_reason"]
                            text = delta.get("content", "") or delta.get("reasoning_content", "")
                            if text:
                                content_parts.append(text)
                                if on_event:
                                    on_event({"type": "text_delta", "text": text})
                            for tcd in delta.get("tool_calls", []) or []:
                                idx = tcd.get("index", 0)
                                slot = tool_calls.setdefault(
                                    idx, {"id": "", "type": "function",
                                          "function": {"name": "", "arguments": ""}}
                                )
                                if tcd.get("id"):
                                    slot["id"] = tcd["id"]
                                fn = tcd.get("function", {}) or {}
                                if fn.get("name"):
                                    slot["function"]["name"] += fn["name"]
                                if fn.get("arguments"):
                                    slot["function"]["arguments"] += fn["arguments"]
                        except (_json.JSONDecodeError, KeyError, IndexError, TypeError):
                            continue
                # success — assemble the message
                msg: dict = {"role": "assistant", "content": "".join(content_parts) or None}
                if tool_calls:
                    msg["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
                return msg, finish
            except Exception as exc:  # noqa: BLE001 - retry transient stream errors
                last_exc = exc
                _time.sleep(1.5 * (_attempt + 1))

        raise ProviderInvocationError(
            f"{self.name}: stream tool turn error (3 次重试后仍失败): {last_exc}"
        ) from last_exc

    # -- health / introspection ----------------------------------------------
    def health_check(self) -> ProviderHealth:
        """Probe ``/models`` with a short timeout; never raises (R20.4).

        Uses a GET via the same injectable transport contract is POST-only, so
        the default health probe uses a dedicated lightweight urllib GET. Any
        failure degrades to ``available=False`` rather than crashing the control
        plane.
        """
        import urllib.error
        import urllib.request

        url = self._endpoint("models")
        req = urllib.request.Request(
            url, headers={"Authorization": f"Bearer {self.api_key}"}, method="GET"
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=min(self.timeout, 15.0)) as resp:
                ok = resp.status == 200
                latency = (time.monotonic() - started) * 1000.0
                return ProviderHealth(
                    available=ok,
                    detail=f"{self.name}: /models -> {resp.status}",
                    latency_ms=latency,
                )
        except Exception as exc:  # noqa: BLE001 - never crash the control plane
            return ProviderHealth(available=False, detail=f"{self.name}: health probe failed: {exc}")
