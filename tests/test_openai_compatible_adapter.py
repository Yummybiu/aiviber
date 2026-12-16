"""Offline unit tests for the live OpenAI-compatible adapter (task: real backend).

All tests inject a fake transport so the suite never touches the network and
stays deterministic. Covers request shaping, response parsing, retry on
transient faults, key failover on auth rejection, and non-retryable errors.
"""

from __future__ import annotations

import json

import pytest

from dual_ai_orchestrator.providers.interface import Capability, Completion, Prompt, Role
from dual_ai_orchestrator.providers.openai_compatible import (
    OpenAICompatibleAdapter,
    ProviderInvocationError,
)


def _ok_body(text: str = "你好", model: str = "gpt-5.5") -> bytes:
    return json.dumps(
        {
            "model": model,
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        }
    ).encode("utf-8")


def _err_body(message: str) -> bytes:
    return json.dumps({"error": {"message": message}}).encode("utf-8")


class _ScriptedTransport:
    """Returns scripted ``(status, body)`` per call and records every request."""

    def __init__(self, responses: list[tuple[int, bytes]]) -> None:
        self._responses = responses
        self.calls: list[dict] = []

    def __call__(self, url: str, headers: dict, body: bytes, timeout: float):
        self.calls.append(
            {"url": url, "headers": headers, "body": json.loads(body.decode("utf-8")), "timeout": timeout}
        )
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        return self._responses[idx]


def _adapter(transport, **kw) -> OpenAICompatibleAdapter:
    return OpenAICompatibleAdapter(
        name="t",
        model="gpt-5.5",
        api_key="primary",
        transport=transport,
        sleep=lambda _s: None,  # no real backoff in tests
        **kw,
    )


def test_capabilities_include_stateless_for_verifier() -> None:
    caps = _adapter(_ScriptedTransport([(200, _ok_body())])).capabilities()
    assert Capability.STATELESS_SESSION in caps
    assert Capability.LONG_CONTEXT in caps


def test_invoke_builds_messages_and_parses_completion() -> None:
    tr = _ScriptedTransport([(200, _ok_body("结果"))])
    adapter = _adapter(tr)
    prompt = Prompt(system="系统", user="干活", context={"k": "v"})
    out = adapter.invoke(Role.EXECUTOR, prompt)

    assert isinstance(out, Completion)
    assert out.text == "结果"
    assert out.provider_name == "t"
    assert out.raw["usage"]["total_tokens"] == 13

    # request shaping: system + user message, context folded into user turn.
    sent = tr.calls[0]
    assert sent["url"].endswith("/chat/completions")
    assert sent["headers"]["Authorization"] == "Bearer primary"
    msgs = sent["body"]["messages"]
    assert msgs[0] == {"role": "system", "content": "系统"}
    assert msgs[1]["role"] == "user"
    assert "干活" in msgs[1]["content"]
    assert '"k": "v"' in msgs[1]["content"] or '"k":"v"' in msgs[1]["content"]


def test_string_prompt_becomes_single_user_message() -> None:
    tr = _ScriptedTransport([(200, _ok_body())])
    _adapter(tr).invoke("supervisor", "hi")
    assert tr.calls[0]["body"]["messages"] == [{"role": "user", "content": "hi"}]


def test_retries_then_succeeds_on_transient_5xx() -> None:
    tr = _ScriptedTransport([(503, _err_body("busy")), (503, _err_body("busy")), (200, _ok_body("ok"))])
    out = _adapter(tr, max_retries=2).invoke(Role.EXECUTOR, "x")
    assert out.text == "ok"
    assert len(tr.calls) == 3


def test_retries_on_429() -> None:
    tr = _ScriptedTransport([(429, _err_body("rate")), (200, _ok_body("done"))])
    out = _adapter(tr, max_retries=2).invoke(Role.EXECUTOR, "x")
    assert out.text == "done"
    assert len(tr.calls) == 2


def test_auth_rejection_fails_over_to_backup_key() -> None:
    # primary key -> 401 (no retry), backup key -> 200.
    tr = _ScriptedTransport([(401, _err_body("bad key")), (200, _ok_body("via backup"))])
    adapter = _adapter(tr, backup_api_key="backup", max_retries=2)
    out = adapter.invoke(Role.EXECUTOR, "x")
    assert out.text == "via backup"
    # exactly two calls: one per key, no retry on 401.
    assert len(tr.calls) == 2
    assert tr.calls[0]["headers"]["Authorization"] == "Bearer primary"
    assert tr.calls[1]["headers"]["Authorization"] == "Bearer backup"


def test_non_retryable_4xx_raises_immediately() -> None:
    tr = _ScriptedTransport([(400, _err_body("bad request"))])
    with pytest.raises(ProviderInvocationError) as exc:
        _adapter(tr).invoke(Role.EXECUTOR, "x")
    assert exc.value.status == 400
    assert len(tr.calls) == 1


def test_all_keys_exhausted_raises_with_status() -> None:
    tr = _ScriptedTransport([(401, _err_body("bad"))])
    adapter = _adapter(tr, backup_api_key="backup")
    with pytest.raises(ProviderInvocationError) as exc:
        adapter.invoke(Role.EXECUTOR, "x")
    assert exc.value.status == 401
    # primary + backup, each tried once (401 not retried).
    assert len(tr.calls) == 2


def test_malformed_response_raises() -> None:
    tr = _ScriptedTransport([(200, b"not json")])
    with pytest.raises(ProviderInvocationError):
        _adapter(tr).invoke(Role.EXECUTOR, "x")


def test_transport_error_is_retried_then_raised() -> None:
    def boom(url, headers, body, timeout):
        raise ProviderInvocationError("transport error: timeout")

    with pytest.raises(ProviderInvocationError):
        _adapter(boom, max_retries=1).invoke(Role.EXECUTOR, "x")
