"""Front-end (_PAGE) structural integrity + event-coverage guard.

The whole web UI lives in one big Python string (`unified_web._PAGE`): HTML + CSS
+ ~560 lines of JS. A syntax slip (unbalanced braces, an unclosed tag) or a new
backend SSE event type the front-end forgot to render would *not* be caught by
importing the module — the bug only shows in the browser. These tests fossilise
the manual sanity checks so any future edit to the UI is guarded automatically.
"""

from __future__ import annotations

import re

import dual_ai_orchestrator.app.unified_web as web


def _js_block() -> str:
    return web._PAGE.split("<script>")[-1].split("</script>")[0]


# --- structural balance -----------------------------------------------------
def test_style_script_body_tags_balanced():
    p = web._PAGE
    assert p.count("<style>") == p.count("</style>") == 1
    assert p.count("<script>") == p.count("</script>") == 1
    assert p.count("<body>") == p.count("</body>") == 1


def test_js_braces_and_parens_balanced():
    js = _js_block()
    assert js.count("{") == js.count("}"), "JS curly braces unbalanced"
    assert js.count("(") == js.count(")"), "JS parens unbalanced"


def test_page_is_nonempty_html():
    assert web._PAGE.lstrip().lower().startswith("<!doctype html>")
    assert len(web._PAGE) > 10000


# --- backend→front-end event coverage (the real anti-drift guard) -----------
def _backend_emitted_types() -> set[str]:
    import pathlib

    src = pathlib.Path(web.__file__).parent / "autonomous.py"
    text = src.read_text(encoding="utf-8")
    return set(re.findall(r'"type":\s*"([a-z_]+)"', text))


def _frontend_handled_types() -> set[str]:
    return set(re.findall(r"ev\.type==='([a-z_]+)'", web._PAGE))


def test_every_backend_event_is_rendered_by_frontend():
    """Each event type the autonomous backend emits must have a front-end branch.

    This is the bug class that bit `warning` once: emitted but never rendered, so
    the user silently never saw it. If this fails, add an `ev.type==='X'` branch
    in vibeRender (or confirm the event is intentionally consumed elsewhere).
    """
    emitted = _backend_emitted_types()
    handled = _frontend_handled_types()
    missing = emitted - handled
    assert not missing, f"backend emits but front-end never renders: {sorted(missing)}"
