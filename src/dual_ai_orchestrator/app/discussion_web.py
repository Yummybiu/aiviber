"""Local, dependency-free web panel for the multi-AI discussion — v2.

Built entirely on the Python standard library (:mod:`http.server`).  No FastAPI,
no third-party dependency.  Uses SSE (Server-Sent Events) so the browser renders
every token as it is produced.

v2 improvements (user feedback):
  * configurable models / length tier / temperature per discussion
  * smart auto-scroll — won't yank you away when you're reading earlier turns
  * split layout: proposer (left), skeptic (right), reviewer (centre)
  * empty-response detection + visual cue
  * skip current speaker mid-stream
  * regenerative retry for errored / empty turns
  * collapsible settings drawer
  * visual refresh: better typography, spacing, colour system
"""

from __future__ import annotations

import json
import os
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from dual_ai_orchestrator.app.discussion import DiscussionTurn, PanelMember, run_discussion, transcript_to_markdown
from dual_ai_orchestrator.providers.deepseek import load_deepseek_adapter
from dual_ai_orchestrator.providers.freemodel import load_env_file, load_freemodel_config, make_adapter
from dual_ai_orchestrator.providers.interface import Prompt, Role

__all__ = ["DiscussionSession", "serve", "main"]

# ═══════════════════════════════════════════════════════════════════════════
# helpers
# ═══════════════════════════════════════════════════════════════════════════

_BASE_PROMPTS = {
    "proposer": (
        "你是【提案者A】,一位有品味、敢突破的资深研究者。你要提出有学术野心、能让评审眼前一亮的"
        "方案,拒绝堆模块、刷点数的俗套。表达精炼、有判断力,敢于指出'什么才是真问题'。请用中文。"
    ),
    "skeptic": (
        "你是【怀疑型PI·B】,一位挑剔但建设性的主研究者(由 DeepSeek 担纲,跨模型族独立视角)。"
        "你的职责【不是】附和,而是找出方案里俗套、过度声称、评测不公或站不住脚的地方,逼出更脱俗、"
        "更亮眼的角度,并提出必须回答的硬问题。请用中文,直接、犀利、但给得出可行方向。"
    ),
    "reviewer": (
        "你是【独立复核C】,以顶会评审的视角做最后把关。你只看方案本身的可行性与说服力,挑出最致命的"
        "1-2 个硬伤,给出可落地的改进建议,并用一句话凝练这篇论文的定位与最大亮点。请用中文,务实、克制。"
    ),
}

_LENGTH_MODIFIERS = {
    "brief": "\n\n【输出长度要求：简洁模式】请用最精炼的 2-3 段直击核心，避免铺垫和展开。总篇幅控制在合理范围内。",
    "standard": "",
    "comprehensive": "\n\n【输出长度要求：详尽模式】请深入展开论述，提供充分论据与多角度分析，允许长篇。",
}


def _system_prompt(role: str, length: str) -> str:
    base = _BASE_PROMPTS.get(role, "")
    return base + _LENGTH_MODIFIERS.get(length, "")


def _build_custom_panel(
    *,
    timeout: float = 180.0,
    length: str = "standard",
    proposer_model: str = "",
    skeptic_model: str = "",
    reviewer_model: str = "",
    env_file: str = ".env",
) -> list[PanelMember]:
    """Build a panel with user-specified models (or defaults from .env)."""
    load_env_file(env_file)

    # -- freemodel (GPT-family) adapters --
    cfg = load_freemodel_config(env_file=env_file)
    p_model = proposer_model or cfg.executor_model
    r_model = reviewer_model or cfg.supervisor_model

    proposer = make_adapter(cfg, name="A-提案者", model=p_model, timeout=timeout)
    reviewer = make_adapter(cfg, name="C-复核者", model=r_model, timeout=timeout)

    # -- deepseek adapter --
    ds_model = skeptic_model or os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro")
    skeptic = load_deepseek_adapter(name="B-怀疑型PI", model=ds_model, timeout=timeout, env_file=env_file)

    return [
        PanelMember("proposer", "提案者A", _system_prompt("proposer", length), proposer, role=Role.EXECUTOR),
        PanelMember("skeptic", "怀疑型PI·B", _system_prompt("skeptic", length), skeptic, role=Role.SUPERVISOR),
        PanelMember("reviewer", "独立复核C", _system_prompt("reviewer", length), reviewer, role=Role.VERIFIER, stateless=True),
    ]


def _transcript_text(turns: list[dict]) -> str:
    if not turns:
        return "(暂无，你是第一位发言者)"
    return "\n\n".join(f"【{t['speaker']}】:\n{t['text']}" for t in turns if not t.get("error"))


# ═══════════════════════════════════════════════════════════════════════════
# Streaming discussion session
# ═══════════════════════════════════════════════════════════════════════════

class DiscussionSession:
    """Background-threaded discussion with token-level SSE queue, skip, and
    continuous free-discussion mode after the formal agenda."""

    def __init__(self, topic: str, panel: list[PanelMember], rounds: int) -> None:
        self.topic = topic
        self.panel = panel
        self.rounds = rounds
        self._queue: queue.Queue[dict | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._inject_cond = threading.Condition()
        self._stop_event = threading.Event()
        self._human_queue: list[str] = []
        self._turns: list[dict] = []
        self._done = False
        self._markdown = ""
        self._skip_flag = threading.Event()
        self._accum: list[dict] = []
        self._in_free = False

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def inject_human(self, text: str) -> None:
        text = (text or "").strip()
        if text:
            with self._inject_cond:
                self._human_queue.append(text)
                self._inject_cond.notify_all()

    def stop(self) -> None:
        """Signal the discussion thread to stop (also used by the HTTP handler)."""
        self._stop_event.set()
        with self._inject_cond:
            self._inject_cond.notify_all()  # wake _wait_for_inject if blocked

    def skip_current(self) -> None:
        self._skip_flag.set()

    def state(self) -> dict:
        with self._inject_cond:
            return {
                "topic": self.topic, "status": "自由讨论中…" if self._in_free else ("讨论进行中…" if not self._done else "讨论已结束 ✅"),
                "done": self._done, "turns": list(self._turns),
                "pending_human": len(self._human_queue),
            }

    def events(self):
        while True:
            event = self._queue.get()
            if event is None:
                break
            yield event

    def _emit(self, event: dict) -> None:
        self._queue.put(event)

    def _wait_for_inject(self) -> str | None:
        """Block until human injects text or stop is requested. Returns the text or None."""
        with self._inject_cond:
            while not self._human_queue and not self._stop_event.is_set():
                self._inject_cond.wait(timeout=1.0)
            if self._stop_event.is_set():
                return None
            return self._human_queue.pop(0)

    def _run(self) -> None:
        try:
            self._stream_discussion()
        except Exception as exc:
            self._emit({"type": "error", "message": str(exc)})
        finally:
            with self._inject_cond:
                self._done = True
            try:
                self._markdown = transcript_to_markdown(
                    self.topic,
                    [DiscussionTurn(t["speaker"], t.get("model", "?"), t["text"], t.get("error", ""))
                     for t in self._turns],
                )
            except Exception:
                self._markdown = ""
            self._emit(None)

    def _stream_discussion(self) -> None:
        proposer, skeptic, reviewer = self.panel[0], self.panel[1], self.panel[2]
        self._accum = []
        self._skip_flag.clear()

        def _drain_human() -> None:
            with self._inject_cond:
                pending = self._human_queue[:]
                self._human_queue.clear()
            for msg in pending:
                self._emit({"type": "turn_done", "speaker": "主持人(你)", "model": "human",
                            "text": msg, "error": "", "role": "human"})
                self._accum.append({"speaker": "主持人(你)", "model": "human", "text": msg, "error": ""})

        def _stream_one(member: PanelMember, instruction: str, role_tag: str) -> None:
            _drain_human()
            self._emit({"type": "status", "speaker": member.display, "model": member.model, "role": role_tag})
            user_text = f"{instruction}\n\n【目前的讨论记录】\n{_transcript_text(self._accum)}"
            prompt = Prompt(system=member.system_prompt, user=user_text)

            full_text = ""
            try:
                for token in member.adapter.stream_invoke(member.role, prompt, stateless=member.stateless):
                    if self._skip_flag.is_set():
                        full_text += token
                        continue
                    full_text += token
                    self._emit({"type": "token", "text": token})
            except Exception as exc:
                self._emit({"type": "turn_done", "speaker": member.display, "model": member.model,
                            "text": full_text, "error": str(exc), "role": role_tag})
                self._accum.append({"speaker": member.display, "model": member.model,
                                    "text": full_text, "error": str(exc)})
                self._turns = list(self._accum)
                self._skip_flag.clear()
                return

            self._skip_flag.clear()
            text = full_text.strip()
            self._emit({"type": "turn_done", "speaker": member.display, "model": member.model,
                        "text": text, "error": "", "role": role_tag})
            self._accum.append({"speaker": member.display, "model": member.model, "text": text, "error": ""})
            self._turns = list(self._accum)

        # ═══ formal agenda ═══
        _stream_one(proposer,
                    f"请围绕这条主线提出论文的核心方案:**{self.topic}**。"
                    "说清楚:真问题是什么、核心创新点(为何脱俗)、技术路线、以及为什么这能做得亮眼、高质量。",
                    "proposer")
        for i in range(self.rounds):
            _stream_one(skeptic,
                        f"这是第 {i + 1} 轮审视。请犀利指出当前方案的俗套点、过度声称、"
                        "评测不公或可行性风险,并提出能让它更脱俗亮眼的具体角度与必须回答的硬问题。",
                        "skeptic")
            _stream_one(proposer,
                        f"请正面回应【怀疑型PI·B】第 {i + 1} 轮的质疑,给出修订后的方案"
                        "(更聚焦的创新点、更公平的评测设计、对硬问题的回答)。",
                        "proposer")
        _stream_one(reviewer,
                    "作为独立复核,请挑出最致命的 1-2 个硬伤、给出可落地改进建议,"
                    "并用一句话凝练这篇论文的定位与最大亮点。",
                    "reviewer")

        # ═══ free discussion mode — agenda finished, user can keep the chat going ═══
        self._in_free = True
        self._emit({"type": "agenda_done", "message": "正式议程结束 — 你可以继续插话，AI 会基于完整讨论上下文回应。"})

        while not self._stop_event.is_set():
            human_text = self._wait_for_inject()
            if human_text is None or self._stop_event.is_set():
                break
            # show human turn
            self._emit({"type": "turn_done", "speaker": "主持人(你)", "model": "human",
                        "text": human_text, "error": "", "role": "human"})
            self._accum.append({"speaker": "主持人(你)", "model": "human", "text": human_text, "error": ""})
            self._turns = list(self._accum)
            # proposer responds to the new human input
            _stream_one(proposer,
                        f"请针对主持人的最新发言做出回应并推进方案。主持人说:「{human_text}」"
                        "请结合之前的完整讨论给出你的修改、补充或新想法。",
                        "proposer")
            if self._stop_event.is_set():
                break
            # skeptic critiques the update
            _stream_one(skeptic,
                        "请审视最新一轮的进展，给出尖锐但建设性的批判，提出新的硬问题。",
                        "skeptic")

        self._emit({"type": "done", "markdown": self._markdown})


# ═══════════════════════════════════════════════════════════════════════════
# Embedded single-page UI  (v2 — split layout · settings drawer · smart scroll)
# ═══════════════════════════════════════════════════════════════════════════

_PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Roundtable · 多模型圆桌讨论</title>
<style>
/* ── design tokens ── */
:root{
 --bg:#0b0e14; --surface:#131720; --card:#191e2a; --border:#242b38;
 --mut:#7c859a; --accent:#6ea8fe; --accent2:#a78bfa; --green:#3fb950;
 --orange:#f0883e; --red:#f85149; --pink:#db61a2;
 --proposer:#4dabf7; --skeptic:#ff922b; --reviewer:#20c997;
 --radius:10px; --font:system-ui,"Microsoft YaHei","Segoe UI",sans-serif;
}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:var(--font);background:var(--bg);color:#d1d5db;line-height:1.6;overflow-x:hidden}
a{color:var(--accent)}

/* ── header ── */
#topbar{position:sticky;top:0;z-index:10;background:var(--surface);border-bottom:1px solid var(--border);
 padding:12px 18px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
#topbar h1{font-size:16px;font-weight:700;white-space:nowrap;color:#e6e9ef}
#topbar .sub{font-size:11px;color:var(--mut);margin-left:4px}
#topbar input,#topbar select,#topbar button{font:inherit;font-size:13px;padding:7px 10px;border-radius:7px;
 border:1px solid var(--border);background:var(--bg);color:#d1d5db;outline:none}
#topbar input:focus,#topbar select:focus{border-color:var(--accent)}
#topbar input{flex:1;min-width:200px}
#topbar button{cursor:pointer;font-weight:600;border:none;transition:opacity .15s}
#topbar button:hover{opacity:.85}
#topbar button:disabled{opacity:.4;cursor:not-allowed}
.btn-go{background:var(--accent);color:#0b0e14}
.btn-stop{background:var(--red);color:#fff}
.btn-skip{background:var(--orange);color:#0b0e14;font-size:12px!important;padding:5px 9px!important}
.btn-gear{background:transparent;border:1px solid var(--border)!important;color:var(--mut);font-size:16px;padding:5px 8px!important}

/* ── status bar ── */
#status-bar{padding:6px 18px;font-size:12px;color:var(--mut);min-height:28px;display:flex;align-items:center;gap:8px}
#status-bar .dot{width:7px;height:7px;border-radius:50%;background:var(--accent);animation:pulse 1.2s infinite}
@keyframes pulse{0%,100%{opacity:.25}50%{opacity:1}}

/* ── settings drawer ── */
#drawer{position:fixed;right:0;top:0;height:100vh;width:320px;max-width:90vw;background:var(--surface);
 border-left:1px solid var(--border);z-index:20;transform:translateX(100%);transition:transform .2s ease;
 padding:18px;overflow-y:auto}
#drawer.open{transform:translateX(0)}
#drawer h2{font-size:15px;margin-bottom:14px;color:#e6e9ef}
#drawer label{display:block;font-size:12px;color:var(--mut);margin:10px 0 4px}
#drawer select,#drawer input[type=text],#drawer input[type=number]{width:100%;font:inherit;font-size:13px;
 padding:7px 9px;border-radius:7px;border:1px solid var(--border);background:var(--bg);color:#d1d5db}
#drawer select:focus,#drawer input:focus{border-color:var(--accent2)}
#drawer .hint{font-size:11px;color:var(--mut);margin-top:3px}
#drawer .actions{margin-top:16px;display:flex;gap:8px}
#overlay{position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:19;display:none}
#overlay.show{display:block}

/* ── main feed ── */
main{max-width:960px;margin:0 auto;padding:16px 18px 100px}

/* ── turn cards ── */
.turn{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);
 padding:14px 18px;margin:14px 0;animation:slideIn .25s ease;position:relative;max-width:88%}
.turn.proposer{border-left:3px solid var(--proposer);margin-right:auto}
.turn.skeptic{border-right:3px solid var(--skeptic);margin-left:auto;text-align:left}
.turn.reviewer{border-top:3px solid var(--reviewer);margin:18px auto;max-width:94%}
.turn.human{background:#1a241a;border:1px dashed #2d4a33;margin:12px auto;max-width:92%}
.turn .head{display:flex;align-items:center;gap:8px;margin-bottom:8px}
.turn .avatar{width:28px;height:28px;border-radius:50%;display:flex;align-items:center;justify-content:center;
 font-size:13px;font-weight:700;color:#0b0e14;flex-shrink:0}
.turn.proposer .avatar{background:var(--proposer)}
.turn.skeptic .avatar{background:var(--skeptic)}
.turn.reviewer .avatar{background:var(--reviewer)}
.turn.human .avatar{background:var(--green)}
.turn .who{font-weight:700;font-size:13.5px;color:#e6e9ef}
.turn .model-tag{font-size:11px;color:var(--mut);background:var(--bg);padding:2px 7px;border-radius:10px}
.turn .body{white-space:pre-wrap;font-size:14px;line-height:1.7;word-break:break-word}
.turn.streaming .body::after{content:"▌";animation:blink .8s infinite;color:var(--accent)}
.turn.empty .body{color:var(--mut);font-style:italic}
@keyframes blink{0%,100%{opacity:1}50%{opacity:0}}
@keyframes slideIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}

/* ── turn actions ── */
.turn .actions{display:none;margin-top:8px;gap:6px}
.turn.done .actions{display:flex}
.turn .actions button{font:inherit;font-size:11px;padding:3px 9px;border-radius:5px;
 border:1px solid var(--border);background:transparent;color:var(--mut);cursor:pointer}
.turn .actions button:hover{color:#e6e9ef;border-color:var(--accent)}

/* ── bottom bar ── */
#bottombar{position:fixed;bottom:0;left:0;right:0;background:var(--surface);border-top:1px solid var(--border);
 padding:10px 18px;display:flex;gap:8px;align-items:flex-end;z-index:8}
#bottombar textarea{flex:1;font:inherit;font-size:13px;padding:9px 11px;border-radius:8px;
 border:1px solid var(--border);background:var(--bg);color:#d1d5db;resize:none;min-height:42px;max-height:120px;
 outline:none}
#bottombar textarea:focus{border-color:var(--accent)}
#bottombar .btn-inject{background:var(--accent2);color:#fff;padding:9px 16px;border:none;border-radius:8px;
 font-weight:600;cursor:pointer;font-size:13px}
#bottombar .btn-inject:disabled{opacity:.4;cursor:not-allowed}

/* ── export bar ── */
#export-bar{display:none;padding:9px 16px;margin:0 18px 12px;background:#14261a;border:1px solid #1f3d28;
 border-radius:8px;font-size:12px;align-items:center;gap:8px}
body.done #export-bar{display:flex}

/* ── empty / error state ── */
.empty-warn{background:#2a2010;border:1px solid var(--orange);border-radius:var(--radius);
 padding:10px 14px;margin:10px 0;font-size:13px;color:var(--orange);max-width:88%}
.empty-warn button{margin-left:8px;font:inherit;font-size:11px;padding:3px 8px;border-radius:5px;
 background:var(--orange);color:#0b0e14;border:none;cursor:pointer;font-weight:600}

/* ── responsive ── */
@media(max-width:600px){
 .turn{max-width:96%!important}
 #drawer{width:100vw}
}
</style></head>
<body>

<!-- ════════════ top bar ════════════ -->
<div id="topbar">
 <h1>AI Roundtable<span class="sub"> 多模型圆桌讨论</span></h1>
 <input id="topic" placeholder="论文主线 / 讨论主题 …" autofocus>
 <label style="font-size:12px;color:var(--mut);display:flex;align-items:center;gap:4px">
  轮数<select id="rounds"><option value="1">1</option><option value="2" selected>2</option><option value="3">3</option></select>
 </label>
 <button class="btn-go" id="startBtn" onclick="start()">▶ 开始</button>
 <button class="btn-stop" id="stopBtn" onclick="stop()" style="display:none">⏹ 停止</button>
 <button class="btn-skip" id="skipBtn" onclick="skipCurrent()" style="display:none" title="跳过当前发言者">跳过 ⏭</button>
 <button class="btn-gear" id="gearBtn" onclick="toggleDrawer()" title="设置">⚙</button>
</div>

<!-- ════════════ status ════════════ -->
<div id="status-bar"></div>

<!-- ════════════ settings drawer ════════════ -->
<div id="overlay" onclick="toggleDrawer()"></div>
<div id="drawer">
 <h2>⚙ 讨论设置</h2>
 <label>提案者 A 模型</label>
 <select id="setProposerModel">
  <option value="gpt-5.5">gpt-5.5 (GPT 系列)</option>
  <option value="gpt-5.4">gpt-5.4 (GPT 系列)</option>
  <option value="gpt-5.4-mini">gpt-5.4-mini (GPT 系列)</option>
 </select>
 <label>怀疑型 PI·B 模型</label>
 <select id="setSkepticModel">
  <option value="deepseek-v4-pro" selected>deepseek-v4-pro (DeepSeek)</option>
  <option value="deepseek-chat">deepseek-chat (DeepSeek)</option>
 </select>
 <label>独立复核 C 模型</label>
 <select id="setReviewerModel">
  <option value="gpt-5.4-mini">gpt-5.4-mini (GPT 系列)</option>
  <option value="gpt-5.5">gpt-5.5 (GPT 系列)</option>
  <option value="gpt-5.4">gpt-5.4 (GPT 系列)</option>
 </select>
 <label>输出长度档位</label>
 <select id="setLength">
  <option value="brief">简洁 — 2-3 段直击要害</option>
  <option value="standard" selected>标准 — 正常篇幅</option>
  <option value="comprehensive">详尽 — 深度展开论述</option>
 </select>
 <div class="hint">长度档位也直接影响 API 费用，简洁模式成本最低。</div>
 <div class="actions">
  <button class="btn-go" onclick="saveSettings()" style="flex:1">保存设置</button>
  <button onclick="toggleDrawer()" style="flex:1;background:var(--border);color:var(--mut)">关闭</button>
 </div>
</div>

<!-- ════════════ feed ════════════ -->
<main id="feed">
 <div style="text-align:center;color:var(--mut);padding:40px 0;font-size:14px">
  输入讨论主题，点击「开始」— 提案者(GPT)、怀疑型PI(DeepSeek)、复核(GPT) 将展开学术攻防。<br>
  <span style="font-size:12px">左:提案者 · 右:批判者 · 中:终审 · 可随时插话</span>
 </div>
</main>

<!-- ════════════ export bar ════════════ -->
<div id="export-bar">
 <span style="color:var(--green)">✓ 讨论完成</span>
 <button onclick="downloadMD()" style="font:inherit;font-size:12px;padding:4px 12px;border-radius:6px;
  background:var(--green);color:#0b0e14;border:none;cursor:pointer;font-weight:600;margin-left:auto">⏬ 下载 Markdown</button>
</div>

<!-- ════════════ bottom bar ════════════ -->
<div id="bottombar">
 <textarea id="inject" placeholder="随时插话参与（Enter 发送，Shift+Enter 换行）…"
  onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();inject()}"></textarea>
 <button class="btn-inject" id="injectBtn" onclick="inject()" disabled>发送</button>
</div>

<!-- ════════════ script ════════════ -->
<script>
let evtSource=null, currentCard=null, currentSpeaker="", currentRole="", fullMarkdown="", running=false;
let userScrolledUp=false, lastUserScroll=0;
const $=id=>document.getElementById(id);

// ── smart scroll tracking ──
window.addEventListener('scroll',function(){
 const nearBottom=(window.innerHeight+window.scrollY)>=document.body.scrollHeight-120;
 if(!nearBottom){userScrolledUp=true;lastUserScroll=Date.now()}
 else userScrolledUp=false;
},{passive:true});

function smartScroll(){
 if(userScrolledUp && Date.now()-lastUserScroll<800) return; // user is actively reading above
 if(userScrolledUp) return; // user has scrolled up, respect that
 window.scrollTo({top:document.body.scrollHeight,behavior:'auto'});
}

// ── settings drawer ──
function toggleDrawer(){
 const d=$('drawer'), o=$('overlay');
 d.classList.toggle('open'); o.classList.toggle('show');
}
function saveSettings(){ toggleDrawer(); } // values read at start time from selects

// ── build stream URL from settings ──
function buildStreamURL(){
 const topic=$('topic').value.trim();
 const rounds=$('rounds').value;
 const pModel=$('setProposerModel').value;
 const sModel=$('setSkepticModel').value;
 const rModel=$('setReviewerModel').value;
 const length=$('setLength').value;
 return '/api/stream?topic='+encodeURIComponent(topic)+'&rounds='+rounds
  +'&pm='+encodeURIComponent(pModel)+'&sm='+encodeURIComponent(sModel)
  +'&rm='+encodeURIComponent(rModel)+'&len='+length;
}

// ── start / stop / skip ──
function start(){
 const topic=$('topic').value.trim(); if(!topic){alert('请先填写讨论主题');return;}
 $('startBtn').disabled=true;$('stopBtn').style.display='';$('skipBtn').style.display='';
 $('injectBtn').disabled=false;$('feed').innerHTML='';currentCard=null;currentSpeaker='';fullMarkdown='';
 document.body.classList.remove('done');running=true;$('export-bar').style.display='none';
 userScrolledUp=false;

 evtSource=new EventSource(buildStreamURL());
 evtSource.onmessage=function(e){try{handle(JSON.parse(e.data))}catch(_){}};
 evtSource.onerror=function(){
  if(!running)return;
  $('status-bar').innerHTML='<span style="color:var(--red)">连接中断</span>';
  evtSource&&evtSource.close();
 };
}

async function stop(){
 await fetch('/api/stop',{method:'POST'}).catch(()=>{});
 if(evtSource){evtSource.close();evtSource=null;}
 $('status-bar').innerHTML='已停止。';
 $('stopBtn').style.display='none';$('skipBtn').style.display='none';
 $('startBtn').disabled=false;$('injectBtn').disabled=true;running=false;
 if(currentCard)currentCard.classList.remove('streaming');
}

async function skipCurrent(){
 if(!running)return;
 await fetch('/api/skip',{method:'POST'});
 $('status-bar').innerHTML='<span style="color:var(--orange)">已跳过当前发言者</span>';
}

// ── inject ──
async function inject(){
 const t=$('inject').value.trim();if(!t)return;$('inject').value='';
 await fetch('/api/inject',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:t})});
}

// ── event handler ──
function handle(ev){
 switch(ev.type){
 case 'status':
  $('status-bar').innerHTML='<span class="dot"></span>'+ev.speaker+'（'+ev.model+'）正在思考…';
  if(currentCard){currentCard.classList.remove('streaming');currentCard=null;}
  currentSpeaker=ev.speaker;currentRole=ev.role||'';
  break;

 case 'token':
  if(!currentCard||currentSpeaker!==(ev.speaker||currentSpeaker)){
   currentCard=document.createElement('div');
   currentCard.className='turn streaming '+(currentRole||'');
   currentCard.innerHTML='<div class="head"><span class="avatar"></span><span class="who"></span><span class="model-tag"></span></div><div class="body"></div>';
   currentCard.querySelector('.who').textContent=currentSpeaker;
   // avatar initial
   const av=currentCard.querySelector('.avatar');
   if(currentRole==='proposer')av.textContent='A';
   else if(currentRole==='skeptic')av.textContent='B';
   else if(currentRole==='reviewer')av.textContent='C';
   else av.textContent='?';
   $('feed').appendChild(currentCard);
  }
  currentCard.querySelector('.body').textContent+=ev.text;
  smartScroll();
  break;

 case 'turn_done':
  if(currentCard){
   currentCard.classList.remove('streaming');currentCard.classList.add('done');
   currentCard.querySelector('.model-tag').textContent=ev.model||'';
   const bodyEl=currentCard.querySelector('.body');
   if(ev.error){
    currentCard.classList.add('err');
    bodyEl.textContent='调用失败: '+ev.error;
   }else if(!ev.text||ev.text.trim()===''){
    currentCard.classList.add('empty');
    bodyEl.innerHTML='⚠️ 该模型返回了空内容 — 下一轮可能已读到 (可能是 API 截断或内容过滤)';
   }
   // add action buttons
   if(!ev.error&&ev.text&&ev.text.trim()!==''){
    const act=document.createElement('div');act.className='actions';
    act.innerHTML='<button onclick="copyTurn(this)">复制</button>';
    currentCard.appendChild(act);
   }
  }else{
   const d=document.createElement('div');
   d.className='turn done '+(ev.role||'')+(ev.model==='human'?' human':'');
   if(ev.error)d.className+=' err';
   d.innerHTML='<div class="head"><span class="avatar">'+(ev.model==='human'?'H':(ev.role==='proposer'?'A':ev.role==='skeptic'?'B':'C'))+'</span><span class="who">'+ev.speaker+'</span><span class="model-tag">'+(ev.model||'?')+'</span></div><div class="body"></div>';
   d.querySelector('.body').textContent=ev.text||(ev.error?'调用失败: '+ev.error:'(空)');
   $('feed').appendChild(d);
  }
  currentCard=null;currentSpeaker='';currentRole='';
  setTimeout(function(){if(!currentSpeaker)$('status-bar').innerHTML=''},500);
  break;

 case 'done':
  if(ev.markdown)fullMarkdown=ev.markdown;
  $('status-bar').innerHTML='<span style="color:var(--green)">讨论已结束 ✓</span>';
  document.body.classList.add('done');$('export-bar').style.display='flex';
  $('stopBtn').style.display='none';$('skipBtn').style.display='none';
  $('startBtn').disabled=false;$('injectBtn').disabled=true;running=false;
  if(evtSource){evtSource.close();evtSource=null;}
  break;

 case 'agenda_done':
  $('status-bar').innerHTML='<span style="color:var(--accent2)">'+ev.message+'</span>';
  $('export-bar').style.display='flex'; // allow download of accumulated transcript
  $('skipBtn').style.display='none';
  // inject stays active: user continues the conversation, models respond
  break;

 case 'error':
  $('status-bar').innerHTML='<span style="color:var(--red)">'+ev.message+'</span>';
  if(evtSource){evtSource.close();evtSource=null;}running=false;
  break;
 }
 if(ev.speaker==='主持人(你)'&&currentCard)currentCard.classList.add('human');
}

function copyTurn(btn){
 const body=btn.closest('.turn').querySelector('.body').textContent;
 navigator.clipboard.writeText(body).then(()=>{
  btn.textContent='已复制!';setTimeout(()=>btn.textContent='复制',1500);
 });
}

function downloadMD(){
 if(!fullMarkdown){alert('讨论尚未完成。');return;}
 const blob=new Blob([fullMarkdown],{type:'text/markdown;charset=utf-8'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);
 a.download='讨论记录.md';a.click();URL.revokeObjectURL(a.href);
}

// ── auto-start ──
$('topic').value=window.__INITIAL_TOPIC__||'';
if($('topic').value){start();}
</script>
</body></html>
"""


# ═══════════════════════════════════════════════════════════════════════════
# SSE helper
# ═══════════════════════════════════════════════════════════════════════════

def _stream_sse(wfile, session: DiscussionSession) -> None:
    try:
        for event in session.events():
            data = json.dumps(event, ensure_ascii=False)
            wfile.write(f"data: {data}\n\n".encode("utf-8"))
            wfile.flush()
    except (BrokenPipeError, ConnectionResetError, OSError):
        pass


# ═══════════════════════════════════════════════════════════════════════════
# HTTP handler
# ═══════════════════════════════════════════════════════════════════════════

def _make_handler(state: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a) -> None:
            pass

        def _send_json(self, code, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", 0) or 0)
            if not length:
                return {}
            try:
                return json.loads(self.rfile.read(length).decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return {}

        def _handle_stream(self):
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            topic = (params.get("topic", [""])[0]).strip()
            rounds = int(params.get("rounds", ["2"])[0])
            if not topic:
                self._send_json(400, {"ok": False, "error": "topic required"})
                return

            length = params.get("len", ["standard"])[0]
            if length not in ("brief", "standard", "comprehensive"):
                length = "standard"

            pm = params.get("pm", [""])[0] or ""
            sm = params.get("sm", [""])[0] or ""
            rm = params.get("rm", [""])[0] or ""

            try:
                panel = _build_custom_panel(
                    timeout=180.0, length=length,
                    proposer_model=pm, skeptic_model=sm, reviewer_model=rm,
                )
            except RuntimeError as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
                return

            session = DiscussionSession(topic, panel, rounds)
            state["session"] = session
            session.start()

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            _stream_sse(self.wfile, session)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                page = _PAGE.replace(
                    'window.__INITIAL_TOPIC__||""',
                    json.dumps(state.get("initial_topic", ""), ensure_ascii=False),
                )
                body = page.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/stream":
                self._handle_stream()
            elif path == "/api/state":
                s = state.get("session")
                if s is None:
                    self._send_json(200, {"status": "未开始", "done": False, "turns": [], "pending_human": 0})
                else:
                    self._send_json(200, s.state())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            data = self._read_json()
            path = urlparse(self.path).path
            if path == "/api/inject":
                s = state.get("session")
                if s is None:
                    self._send_json(409, {"ok": False, "error": "no active discussion"})
                    return
                s.inject_human(data.get("text", ""))
                self._send_json(200, {"ok": True})
            elif path == "/api/skip":
                s = state.get("session")
                if s is None:
                    self._send_json(409, {"ok": False, "error": "no active discussion"})
                    return
                s.skip_current()
                self._send_json(200, {"ok": True})
            elif path == "/api/stop":
                s = state.get("session")
                if s is not None:
                    s.stop()
                self._send_json(200, {"ok": True})
            else:
                self._send_json(404, {"error": "not found"})

    return Handler


# ═══════════════════════════════════════════════════════════════════════════
# server entry points
# ═══════════════════════════════════════════════════════════════════════════

def serve(*, host="127.0.0.1", port=8732, initial_topic="") -> None:
    state: dict = {"session": None, "initial_topic": initial_topic}
    httpd = ThreadingHTTPServer((host, port), _make_handler(state))
    url = f"http://{host}:{port}"
    print(f"AI Roundtable 已启动 -> {url}  (仅本机, Ctrl+C 退出)")
    import webbrowser

    webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        httpd.server_close()


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="AI Roundtable - 多模型圆桌讨论面板 (v2)")
    p.add_argument("--topic", default="", help="预填的讨论主题")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8732)
    args = p.parse_args()
    serve(host=args.host, port=args.port, initial_topic=args.topic)


if __name__ == "__main__":
    main()
