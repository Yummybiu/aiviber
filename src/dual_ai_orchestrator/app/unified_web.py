"""AiViber — unified control tower.

One port (8732), four tabs, one shared work log.  All existing functionality
preserved; the standalone panels on their original ports continue to work.

Tab 1  Monitor  — live Claude Code <-> DeepSeek conversation
Tab 2  Discuss  — multi-AI roundtable (GPT proposer, DeepSeek skeptic, GPT reviewer)
Tab 3  Vibe     — AI executes real tools (files, shell, git)
Tab 4  Auto     — governed autonomous work (Permission Gate + Budget Sentinel)

Design: single SSE backbone; tab switching stops the previous stream and
starts the new one.  The monitor tab watches the shared ``_work_log.jsonl``
and updates no matter which tab generated the events.
"""

from __future__ import annotations

import json, os, queue, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

# ── backend modules (imported lazily inside route handlers) ──
from dual_ai_orchestrator.app.work_log import LOG_PATH, read_events

__all__ = ["serve", "main"]

# ═══════════════════════════════════════════════════════════════════════════
# Monitor SSE  (shared — tails _work_log.jsonl)
# ═══════════════════════════════════════════════════════════════════════════

class _MonitorStream:
    def __init__(self):
        self._q: queue.Queue[dict | None] = queue.Queue()
        self._stop = threading.Event()
        self._pos = 0

    def start(self):
        for ev in read_events():
            self._q.put(ev)
        self._pos = len(read_events())
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self): self._stop.set()

    def events(self):
        while True:
            ev = self._q.get()
            if ev is None: break
            yield ev

    def _run(self):
        while not self._stop.is_set():
            try:
                cur = read_events()
                for ev in cur[self._pos:]:
                    self._q.put(ev)
                self._pos = len(cur)
            except Exception:
                pass
            self._stop.wait(0.5)


# ═══════════════════════════════════════════════════════════════════════════
# Thin SSE wrappers around the existing discussion / vibe / autonomous cores
# ═══════════════════════════════════════════════════════════════════════════

class _DiscussStream:
    def __init__(self, topic: str, rounds: int):
        self.topic = topic; self.rounds = rounds
        self._q: queue.Queue[dict | None] = queue.Queue()
    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
    @staticmethod
    def _build_panel():
        """Build all-DeepSeek panel (freemodel.dev is currently unavailable)."""
        from dual_ai_orchestrator.app.discussion import PanelMember
        from dual_ai_orchestrator.providers.deepseek import load_deepseek_adapter
        from dual_ai_orchestrator.providers.interface import Role

        ds_model = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro")
        t = 120.0
        proposer = load_deepseek_adapter(name="A-提案者", model=ds_model, timeout=t)
        skeptic  = load_deepseek_adapter(name="B-怀疑型PI", model=ds_model, timeout=t)
        reviewer = load_deepseek_adapter(name="C-复核者", model=ds_model, timeout=t)
        return [
            PanelMember("A", "提案者A",
                "你是【提案者A】,一位有品味、敢突破的资深研究者。你要提出有学术野心、能让评审眼前一亮的"
                "方案,拒绝堆模块、刷点数的俗套。表达精炼、有判断力,敢于指出'什么才是真问题'。请用中文。",
                proposer, role=Role.EXECUTOR),
            PanelMember("B", "怀疑型PI·B",
                "你是【怀疑型PI·B】,一位挑剔但建设性的主研究者(跨模型族独立视角)。"
                "你的职责【不是】附和,而是找出方案里俗套、过度声称、评测不公或站不住脚的地方,逼出更脱俗、"
                "更亮眼的角度,并提出必须回答的硬问题。请用中文,直接、犀利、但给得出可行方向。",
                skeptic, role=Role.SUPERVISOR),
            PanelMember("C", "独立复核C",
                "你是【独立复核C】,以顶会评审的视角做最后把关。你只看方案本身的可行性与说服力,挑出最致命的"
                "1-2 个硬伤,给出可落地的改进建议,并用一句话凝练这篇论文的定位与最大亮点。请用中文,务实、克制。",
                reviewer, role=Role.VERIFIER, stateless=True),
        ]

    def _run(self):
        try:
            from dual_ai_orchestrator.app.discussion import DiscussionTurn
            from dual_ai_orchestrator.providers.interface import Prompt

            self._q.put({"type":"status","message":"正在初始化 AI 讨论面板…"})
            panel = self._build_panel()
            proposer, skeptic, reviewer = panel[0], panel[1], panel[2]
            self._q.put({"type":"status","message":"面板就绪，开始学术辩论（提案者A → 怀疑型PI·B → 复核C）…"})
            turns: list = []

            def _transcript(turns_list):
                if not turns_list:
                    return "(暂无，你是第一位发言者)"
                return "\n\n".join(f"【{t.speaker}】:\n{t.text}" for t in turns_list if not t.error)

            def _stream_turn(member, instruction):
                """Stream a single turn: send turn_start, chunks, then final turn event."""
                user_text = f"{instruction}\n\n【目前的讨论记录】\n{_transcript(turns)}"
                prompt = Prompt(system=member.system_prompt, user=user_text)
                self._q.put({"type":"status","message":f"🤔 {member.display} 正在思考…"})
                self._q.put({"type":"turn_start","speaker":member.display,"model":member.model})
                full_text = ""
                try:
                    for chunk in member.adapter.stream_invoke(member.role, prompt, stateless=member.stateless):
                        full_text += chunk
                        self._q.put({"type":"chunk","text":chunk})
                except Exception as exc:
                    self._q.put({"type":"turn","speaker":member.display,"model":member.model,"text":full_text,"error":str(exc)})
                    turns.append(DiscussionTurn(member.display, member.model, full_text, error=str(exc)))
                    return
                full_text = full_text.strip()
                self._q.put({"type":"turn","speaker":member.display,"model":member.model,"text":full_text,"error":""})
                turns.append(DiscussionTurn(member.display, member.model, full_text))

            # Round structure (same as run_discussion)
            _stream_turn(proposer,
                f"请围绕这条主线提出论文的核心方案:**{self.topic}**。"
                "说清楚:真问题是什么、核心创新点(为何脱俗)、技术路线(识别→迁移→评价如何打通)、"
                "以及为什么这能做得亮眼、高质量。")
            for i in range(max(1, self.rounds)):
                _stream_turn(skeptic,
                    f"这是第 {i + 1} 轮审视。请犀利指出当前方案的俗套点、过度声称、评测不公或可行性风险,"
                    "并提出能让它更脱俗亮眼的具体角度与必须回答的硬问题。")
                _stream_turn(proposer,
                    f"请正面回应【怀疑型PI·B】第 {i + 1} 轮的质疑,给出修订后的方案"
                    "(更聚焦的创新点、更公平的评测设计、对硬问题的回答)。")
            _stream_turn(reviewer,
                "作为独立复核,请挑出最致命的 1-2 个硬伤、给出可落地改进建议,"
                "并用一句话凝练这篇论文的定位与最大亮点。")

        except Exception as e:
            import traceback
            traceback.print_exc()
            self._q.put({"type":"error","message":str(e)})
        finally:
            self._q.put({"type":"done"})
            self._q.put(None)
    def events(self):
        while True:
            ev = self._q.get()
            if ev is None: break
            yield ev


class _VibeStream:
    def __init__(self, task: str): self.task = task
    _q: queue.Queue[dict | None] = None
    def start(self):
        self._q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()
    def _run(self):
        try:
            from dual_ai_orchestrator.app.vibe import VibeSession, build_default_vibe_adapters
            ex, su = build_default_vibe_adapters(timeout=180.0)
            VibeSession(self.task, ex, su).run(on_event=lambda ev: self._q.put(ev))
        except Exception as e:
            self._q.put({"type":"error","message":str(e)})
        finally:
            self._q.put(None)
    def events(self):
        while True:
            ev = self._q.get()
            if ev is None: break
            yield ev


class _AutoStream:
    #: project_id(workspace folder) → True while a run is live, so the same
    #: project can't be double-started (which would race two writers on one
    #: workspace) and the UI can tell the user "this project is already running".
    _active: dict[str, bool] = {}
    _active_lock = threading.Lock()

    @classmethod
    def is_active(cls, project: str) -> bool:
        with cls._active_lock:
            return cls._active.get(project or "project", False)

    def __init__(self, task: str, project: str = "", executor_model: str = "", supervisor_model: str = "", directive: str = "",
                 central_question: str = "", primary_claim: str = "", field: str = ""):
        self.task = task; self.project = project
        self.executor_model = executor_model; self.supervisor_model = supervisor_model
        self.directive = directive
        self.central_question = central_question; self.primary_claim = primary_claim; self.field = field
    _q: queue.Queue[dict | None] = None
    def start(self):
        self._q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()
    def _run(self):
        key = self.project or "project"
        # Refuse a double-start of the same project (two writers racing one
        # workspace); tell the user it's already running instead.
        with _AutoStream._active_lock:
            if _AutoStream._active.get(key):
                self._q.put({"type": "error",
                             "message": f"项目「{key}」正在后台运行中，请勿重复启动；"
                                        f"等它停下或换个项目名。"})
                self._q.put(None)
                return
            _AutoStream._active[key] = True
        try:
            from dual_ai_orchestrator.app.autonomous import AutonomousSession
            # db_path="auto" → durable per-project SQLite under the workspace, so
            # the project survives restarts and reopening it resumes from history.
            s = AutonomousSession(self.task, db_path="auto", max_rounds=8,
                                  workspace_dir=self.project or None,
                                  executor_model=self.executor_model or None,
                                  supervisor_model=self.supervisor_model or None,
                                  human_directive=self.directive or None,
                                  central_question=self.central_question or None,
                                  primary_claim=self.primary_claim or None,
                                  field=self.field or None)
            s._queue = self._q  # redirect events
            s._run()
        except Exception as e:
            self._q.put({"type":"error","message":str(e)})
        finally:
            with _AutoStream._active_lock:
                _AutoStream._active.pop(key, None)
            self._q.put(None)
    def events(self):
        while True:
            ev = self._q.get()
            if ev is None: break
            yield ev


# ═══════════════════════════════════════════════════════════════════════════
# Unified HTML shell  (single-page, tabbed, responsive)
# ═══════════════════════════════════════════════════════════════════════════

_PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AiViber</title>
<style>
/* ═══ design tokens ═══ */
:root{
 --bg:#070910; --surface:#0d1119; --surface2:#11161f; --card:#141a26; --card-hi:#192030;
 --border:#222a3a; --border-hi:#2e3850;
 --mut:#6b7689; --txt:#cdd4e4; --txt-hi:#e8ecf5;
 --accent:#6ea8fe; --accent2:#8b7cff; --green:#3fb950; --orange:#f0883e;
 --red:#f85149; --purple:#a78bfa; --cyan:#3ad6c8;
 --proposer:#4dabf7; --skeptic:#ff922b; --reviewer:#20c997;
 --radius:12px; --radius-sm:8px;
 --font:"Inter",system-ui,"Microsoft YaHei","Segoe UI",sans-serif;
 --mono:"Cascadia Code","JetBrains Mono","SF Mono",Consolas,monospace;
 --shadow:0 4px 24px rgba(0,0,0,.35); --shadow-sm:0 2px 8px rgba(0,0,0,.25);
 --glow-accent:0 0 16px rgba(110,168,254,.35);
}
*{box-sizing:border-box;margin:0;padding:0}
*::-webkit-scrollbar{width:10px;height:10px}
*::-webkit-scrollbar-track{background:transparent}
*::-webkit-scrollbar-thumb{background:var(--border-hi);border-radius:6px;border:2px solid transparent;background-clip:content-box}
*::-webkit-scrollbar-thumb:hover{background:var(--mut)}
html{scroll-behavior:smooth}
body{font-family:var(--font);background:var(--bg);color:var(--txt);line-height:1.6;overflow-x:hidden;
 min-height:100vh;position:relative}
/* animated ambient gradient background */
body::before{content:"";position:fixed;inset:0;z-index:-2;
 background:
  radial-gradient(60vw 60vw at 12% -8%,rgba(110,168,254,.10),transparent 60%),
  radial-gradient(50vw 50vw at 100% 0%,rgba(139,124,255,.10),transparent 55%),
  radial-gradient(55vw 55vw at 50% 120%,rgba(58,214,200,.07),transparent 60%);
 animation:bgdrift 24s ease-in-out infinite alternate}
body::after{content:"";position:fixed;inset:0;z-index:-1;opacity:.4;
 background-image:radial-gradient(rgba(255,255,255,.025) 1px,transparent 1px);background-size:42px 42px}
@keyframes bgdrift{0%{transform:translate3d(0,0,0) scale(1)}100%{transform:translate3d(-2%,2%,0) scale(1.08)}}

/* ═══ tab bar ═══ */
#tabbar{position:sticky;top:0;z-index:10;background:rgba(13,17,25,.78);backdrop-filter:blur(14px);
 -webkit-backdrop-filter:blur(14px);border-bottom:1px solid var(--border);
 display:flex;align-items:center;padding:0 18px;gap:2px}
#tabbar .brand{font-size:15.5px;font-weight:800;color:var(--txt-hi);padding:11px 14px 11px 0;margin-right:10px;
 letter-spacing:-.4px;white-space:nowrap;display:flex;align-items:center;gap:9px;
 background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent}
#tabbar .brand .dot{width:9px;height:9px;border-radius:50%;background:var(--accent);
 box-shadow:0 0 10px var(--accent),0 0 4px var(--accent);animation:beacon 2.4s ease-in-out infinite}
@keyframes beacon{0%,100%{box-shadow:0 0 10px var(--accent);opacity:.9}50%{box-shadow:0 0 18px var(--accent),0 0 6px var(--accent2);opacity:1}}
.tab-btn{font:inherit;font-size:13px;padding:11px 16px;border:none;background:transparent;color:var(--mut);
 cursor:pointer;border-bottom:2px solid transparent;transition:color .18s,border-color .18s;font-weight:500;position:relative}
.tab-btn:hover{color:var(--txt)}
.tab-btn.active{color:var(--txt-hi);border-bottom-color:var(--accent)}
#tabbar .status-dot{width:7px;height:7px;border-radius:50%;background:var(--green);margin-left:auto;display:none;box-shadow:0 0 8px var(--green)}
#tabbar .status-dot.on{display:block;animation:pulse 1.5s infinite}
@keyframes pulse{0%,100%{opacity:.4}50%{opacity:1}}

/* ═══ mode toggle ═══ */
.mode-toggle{border:none;padding:5px 14px;border-radius:14px;font:inherit;font-size:11px;font-weight:700;
 cursor:pointer;transition:all .2s;display:flex;align-items:center;gap:5px}
.mode-toggle.vibe{background:#151f18;color:var(--green);border:1px solid #1a3d28}
.mode-toggle.aiviber{background:#0c1824;color:var(--accent);border:1px solid #1a3050}
.mode-toggle .mode-dot{width:6px;height:6px;border-radius:50%}
.mode-toggle.vibe .mode-dot{background:var(--green)}
.mode-toggle.aiviber .mode-dot{background:var(--accent);box-shadow:0 0 6px var(--accent)}

/* ═══ mode banner ═══ */
#mode-banner{padding:8px 18px;font-size:12px;text-align:center;border-bottom:1px solid var(--border)}
#mode-banner.vibe-mode{background:#0c140f;color:var(--green)}
#mode-banner.aiviber-mode{background:#0c111f;color:var(--accent)}

/* ═══ status strip ═══ */
#strip{padding:5px 18px;font-size:11px;color:var(--mut);display:flex;gap:16px;align-items:center;
 border-bottom:1px solid var(--border);min-height:26px;flex-wrap:wrap}

/* ═══ main feed ═══ */
main{max-width:960px;margin:0 auto;padding:14px 18px 100px}

/* ═══ tab-specific panels ═══ */
.panel{display:none}
.panel.active{display:block}

/* ═══ cards ═══ */
.card{background:linear-gradient(180deg,var(--card-hi),var(--card));border:1px solid var(--border);
 border-radius:var(--radius);padding:13px 17px;margin:10px 0;animation:cardin .32s cubic-bezier(.2,.8,.25,1) both;
 max-width:94%;box-shadow:var(--shadow-sm);transition:border-color .2s,box-shadow .2s,transform .2s}
.card:hover{border-color:var(--border-hi);box-shadow:var(--shadow)}
.card.proposer{border-left:3px solid var(--proposer);margin-right:auto}
.card.skeptic{border-right:3px solid var(--skeptic);margin-left:auto}
.card.reviewer{border-top:3px solid var(--reviewer);margin:16px auto;max-width:96%}
.card.human{background:linear-gradient(180deg,#16221a,#121a14);border:1px dashed var(--green);margin:10px auto;max-width:94%}
.card.tool{border-left:3px solid var(--orange)}
.card.tool-result{border-left:3px solid var(--mut)}
.card.gate{border-left:3px solid var(--red)}
.card.review-card{border-left:3px solid var(--purple)}
.card.claude{border-left:3px solid var(--accent)}
.card.deepseek{border-left:3px solid var(--purple)}
.card.plan-card{position:sticky;top:46px;z-index:5;backdrop-filter:blur(8px)}
.card.streaming{border-left:3px solid var(--accent);box-shadow:var(--glow-accent)}
.card.streaming .body::after{content:"\258B";animation:blink .9s steps(1) infinite;color:var(--accent);margin-left:2px}
.live-dot{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--green);margin-left:8px;animation:pulse 1.2s infinite;vertical-align:middle}
@keyframes blink{0%,100%{opacity:1}50%{opacity:0}}
@keyframes cardin{from{opacity:0;transform:translateY(10px) scale(.985)}to{opacity:1;transform:none}}
.card .head{display:flex;align-items:center;gap:8px;margin-bottom:7px;font-size:11px}
.card .who{font-weight:700;font-size:12.5px;letter-spacing:.1px}
.card .tag{font-size:10px;color:var(--mut);background:var(--bg);padding:2px 7px;border-radius:9px;border:1px solid var(--border)}
.card .ts{color:var(--mut);margin-left:auto;font-size:10px}
.card .body{white-space:pre-wrap;font-size:13.5px;line-height:1.72;word-break:break-word;color:var(--txt)}
.card pre{background:#0c111b;padding:9px 11px;border-radius:var(--radius-sm);font-family:var(--mono);font-size:12px;overflow-x:auto;margin:7px 0;border:1px solid var(--border)}
.card code{font-family:var(--mono);font-size:12px;background:#0c111b;padding:1px 5px;border-radius:4px}

.banner{padding:10px 16px;border-radius:var(--radius);font-size:13px;font-weight:700;text-align:center;margin:10px 0;animation:slide .3s ease}
.banner.ok{background:#0c1f14;color:var(--green);border:1px solid #1a3d28}
.banner.rev{background:#1f150a;color:var(--orange);border:1px solid #3d2a1a}
.banner.info{background:#0c1824;color:var(--accent);border:1px solid #1a3050}

/* ═══ research-plan stepper ═══ */
.plan-card .body{padding-top:2px}
.plan-step{display:flex;align-items:center;gap:9px;padding:4px 0;font-size:12.5px;position:relative}
.plan-step .ic{width:20px;height:20px;border-radius:50%;display:flex;align-items:center;justify-content:center;
 font-size:11px;font-weight:700;flex:none;border:1.5px solid var(--border-hi);color:var(--mut);transition:all .3s}
.plan-step.done .ic{background:var(--green);border-color:var(--green);color:#06210e}
.plan-step.current .ic{background:var(--accent);border-color:var(--accent);color:#06121f;box-shadow:var(--glow-accent);animation:pulse 1.8s infinite}
.plan-step.done .lbl{color:var(--txt)}
.plan-step.current .lbl{color:var(--txt-hi);font-weight:600}
.plan-step .lbl{color:var(--mut)}
.plan-step .human-tag{font-size:9.5px;color:var(--orange);border:1px solid var(--orange);border-radius:8px;padding:0 6px;margin-left:4px}
.plan-step:not(:last-child)::before{content:"";position:absolute;left:9.5px;top:24px;width:1.5px;height:calc(100% - 16px);background:var(--border-hi)}
.plan-step.done:not(:last-child)::before{background:var(--green)}
.progress-mini{height:5px;border-radius:3px;background:var(--border);overflow:hidden;margin:8px 0 4px}
.progress-mini > i{display:block;height:100%;background:linear-gradient(90deg,var(--accent),var(--accent2));
 border-radius:3px;transition:width .5s cubic-bezier(.2,.8,.25,1)}
.proj-item{padding:9px 11px;margin:7px 0;border:1px solid var(--border);border-radius:var(--radius-sm);
 cursor:pointer;transition:border-color .18s,background .18s,transform .12s}
.proj-item:hover{border-color:var(--accent2);background:var(--card-hi);transform:translateX(2px)}
.hitl-actions{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}
.hitl-btn{font:inherit;font-size:12px;font-weight:600;padding:7px 14px;border-radius:var(--radius-sm);
 border:1px solid var(--border-hi);background:var(--card-hi);color:var(--txt);cursor:pointer;
 transition:transform .12s,filter .18s,border-color .18s}
.hitl-btn:hover{transform:translateY(-1px);filter:brightness(1.1)}
.hitl-btn.approve{border-color:var(--green);color:var(--green)}
.hitl-btn.direct{border-color:var(--accent);color:var(--accent)}
.hitl-btn.abort{border-color:var(--red);color:var(--red)}
.usage-card{position:sticky;top:46px;z-index:4;backdrop-filter:blur(8px)}
.plan-card{top:128px !important}
.usage-chips{display:flex;gap:8px;flex-wrap:wrap}
.usage-chip{font-size:11.5px;font-weight:600;padding:3px 10px;border-radius:11px;border:1px solid var(--border-hi);background:var(--bg)}
.constitution-box{margin:2px 0 6px;border:1px solid var(--border);border-radius:var(--radius-sm);background:var(--surface2);padding:4px 12px}
.constitution-box summary{cursor:pointer;font-size:12px;color:var(--purple);padding:5px 0;user-select:none}
.constitution-fields{display:flex;flex-direction:column;gap:7px;padding:8px 0 10px}
.constitution-fields input{font:inherit;font-size:12.5px;padding:8px 10px;border-radius:var(--radius-sm);border:1px solid var(--border);background:var(--bg);color:var(--txt);outline:none;transition:border-color .18s}
.constitution-fields input:focus{border-color:var(--purple)}
.modal-overlay{position:fixed;inset:0;z-index:50;background:rgba(5,7,13,.6);backdrop-filter:blur(4px);display:flex;align-items:center;justify-content:center;animation:cardin .2s ease}
.modal-box{background:linear-gradient(180deg,var(--card-hi),var(--card));border:1px solid var(--border-hi);border-radius:var(--radius);padding:18px;width:min(520px,90vw);box-shadow:var(--shadow)}
.modal-title{font-size:14px;font-weight:700;color:var(--txt-hi);margin-bottom:10px}
.modal-input{width:100%;min-height:100px;font:inherit;font-size:13px;padding:10px 12px;border-radius:var(--radius-sm);border:1px solid var(--border);background:var(--bg);color:var(--txt);outline:none;resize:vertical}
.modal-input:focus{border-color:var(--accent)}
.modal-actions{display:flex;justify-content:flex-end;gap:8px;margin-top:12px}

/* ═══ settings ═══ */
.settings-row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;padding:8px 0}
.settings-row label{font-size:11px;color:var(--mut);display:flex;align-items:center;gap:4px}
.settings-row select,.settings-row input{font:inherit;font-size:12px;padding:6px 8px;border-radius:6px;
 border:1px solid var(--border);background:var(--bg);color:#c4cbda}

/* ═══ input bar ═══ */
#input-bar{position:fixed;bottom:0;left:0;right:0;background:rgba(13,17,25,.82);backdrop-filter:blur(14px);
 -webkit-backdrop-filter:blur(14px);border-top:1px solid var(--border);
 padding:11px 18px;display:flex;gap:8px;align-items:flex-end;z-index:8}
#input-bar textarea{flex:1;font:inherit;font-size:13px;padding:10px 12px;border-radius:var(--radius-sm);
 border:1px solid var(--border);background:var(--bg);color:var(--txt);resize:none;min-height:42px;max-height:120px;outline:none;
 transition:border-color .18s,box-shadow .18s}
#input-bar textarea:focus{border-color:var(--accent);box-shadow:var(--glow-accent)}
.btn-primary{background:linear-gradient(180deg,var(--accent),#5b95f0);color:#070910;border:none;padding:10px 20px;border-radius:var(--radius-sm);
 font:inherit;font-size:13px;font-weight:700;cursor:pointer;transition:transform .12s,box-shadow .18s,filter .18s;box-shadow:var(--shadow-sm)}
.btn-primary:hover:not(:disabled){transform:translateY(-1px);box-shadow:var(--glow-accent);filter:brightness(1.05)}
.btn-primary:active:not(:disabled){transform:translateY(0)}
.btn-primary:disabled{opacity:.4;cursor:not-allowed}
.btn-stop{background:linear-gradient(180deg,var(--red),#d83b32);color:#fff;border:none;padding:10px 16px;border-radius:var(--radius-sm);
 font:inherit;font-size:13px;font-weight:700;cursor:pointer;transition:transform .12s,filter .18s}
.btn-stop:hover:not(:disabled){transform:translateY(-1px);filter:brightness(1.08)}
.btn-stop:disabled{opacity:.4}
</style></head>
<body>

<!-- ═══ tab bar ═══ -->
<div id="tabbar">
 <span class="brand"><span class="dot"></span>AiViber</span>
 <button class="tab-btn active" data-tab="monitor" onclick="switchTab('monitor')">监视</button>
 <button class="tab-btn" data-tab="discuss" onclick="switchTab('discuss')">讨论</button>
 <button class="tab-btn" data-tab="vibe" onclick="switchTab('vibe')">执行</button>
 <button class="tab-btn" data-tab="auto" onclick="switchTab('auto')">自治</button>
 <span style="flex:1"></span>
 <button class="mode-toggle vibe" id="modeToggle" onclick="toggleMode()" title="切换 Vibe / AiViber 模式">
  <span class="mode-label">Vibe</span>
 </button>
 <span class="status-dot on" id="liveDot"></span>
</div>

<!-- ═══ mode banner ═══ -->
<div id="mode-banner" class="vibe-mode">Vibe 模式 — 你和 Claude Code 直接协作。需要 AI 监督 AI 时，点右上角切换到 AiViber 模式。</div>

<!-- ═══ status strip ═══ -->
<div id="strip">
 <span id="stripText">监视标签 — 等待 cc 下发任务…</span>
 <span id="stripStats" style="margin-left:auto"></span>
</div>

<!-- ═══ panels ═══ -->
<main>
<!-- MONITOR -->
<div class="panel active" id="panel-monitor">
 <div id="monitor-feed" style="text-align:center;color:var(--mut);padding:40px 0">
  <p style="font-size:15px">等待 cc 开始执行任务…</p>
  <p style="font-size:12px;margin-top:6px">在对话中说 "cc, 做 XXX"，每一步都会实时出现在这里</p>
 </div>
</div>

<!-- DISCUSS -->
<div class="panel" id="panel-discuss">
 <div class="settings-row">
  <input id="discuss-topic" placeholder="论文主线 / 讨论主题 …" style="flex:1;min-width:200px">
  <label>轮数<select id="discuss-rounds"><option>1</option><option selected>2</option><option>3</option></select></label>
  <button class="btn-primary" id="discuss-start" onclick="startDiscuss()">开始讨论</button>
  <button class="btn-stop" id="discuss-stop" onclick="stopStream()" style="display:none">停止</button>
 </div>
 <div id="discuss-feed"></div>
</div>

<!-- VIBE -->
<div class="panel" id="panel-vibe">
 <div class="settings-row">
  <input id="vibe-task" placeholder="描述任务… 例如: 创建一个数据分析脚本" style="flex:1;min-width:200px">
  <button class="btn-primary" id="vibe-start" onclick="startVibe()">执行</button>
  <button class="btn-stop" id="vibe-stop" onclick="stopStream()" style="display:none">停止</button>
 </div>
 <div id="vibe-feed"></div>
</div>

<!-- AUTO -->
<div class="panel" id="panel-auto">
 <div class="settings-row">
  <label>执行者<select id="auto-exec-model" style="min-width:150px"><option>加载中…</option></select></label>
  <label>审查者<select id="auto-sup-model" style="min-width:150px"><option>加载中…</option></select></label>
  <button class="tab-btn" onclick="loadAutoModels()" style="font-size:11px;padding:6px 10px;border:1px solid var(--border);border-radius:6px" title="重新拉取模型列表">↻ 刷新模型</button>
  <button class="tab-btn" onclick="showReport()" style="font-size:11px;padding:6px 10px;border:1px solid var(--border);border-radius:6px" title="查看本项目进展报告">📄 进展报告</button>
  <button class="tab-btn" onclick="showProjects()" style="font-size:11px;padding:6px 10px;border:1px solid var(--border);border-radius:6px" title="查看并切换已有项目">📁 我的项目</button>
  <button class="tab-btn" onclick="exportPaper()" style="font-size:11px;padding:6px 10px;border:1px solid var(--border);border-radius:6px" title="把工作区各章节拼成论文初稿">📝 导出论文</button>
  <button class="tab-btn" onclick="$('auto-upload-input').click()" style="font-size:11px;padding:6px 10px;border:1px solid var(--border);border-radius:6px" title="上传实验结果文件到 inputs/(你跑完实验后用)">📤 上传结果</button>
  <button class="tab-btn" id="auto-continue-btn" onclick="startAuto('已审阅，请继续推进下一步。')" style="font-size:11px;padding:6px 10px;border:1px solid var(--green);border-radius:6px;color:var(--green)" title="基于已有进展继续推进本项目">▶ 继续推进</button>
  <input type="file" id="auto-upload-input" style="display:none" multiple onchange="uploadInputs(this.files)">
 </div>
 <div class="settings-row">
  <input id="auto-project" placeholder="项目目录名 (例: my_paper)" style="width:200px" value="my_project">
  <input id="auto-task" placeholder="描述任务… (全制度执法模式)" style="flex:1;min-width:200px">
  <button class="btn-primary" id="auto-start" onclick="startAuto()">执行</button>
  <button class="btn-stop" id="auto-stop" onclick="stopStream()" style="display:none">停止</button>
 </div>
 <details class="constitution-box">
  <summary>📜 项目宪法（强烈建议填写——核心问题/主张会成为复核基准，AI 不得偏离）</summary>
  <div class="constitution-fields">
   <input id="auto-cq" placeholder="核心研究问题（如：per-timestep 证据学习能否提升脏数据下的鲁棒性？）">
   <input id="auto-pc" placeholder="核心主张（如：逐帧模态可靠性加权在遮挡/噪声下掉点最少且不确定性可校准）">
   <input id="auto-field" placeholder="研究领域（如：多模态动作识别 / 鲁棒融合）">
  </div>
 </details>
 <p style="font-size:12px;color:var(--mut);margin:6px 2px">AI 只在独立工作区 <code>AiViber-Workspace/&lt;项目目录名&gt;</code> 内读写，不会碰主项目。执行者用强模型干活，审查者建议用<b>不同模型族</b>独立审查。</p>
 <div id="auto-feed"></div>
</div>
</main>

<script>
/* ═══ state ═══ */
let activeTab='auto',currentMode='aiviber',evtSource=null,currentCard=null,userScrolled=false,lastScroll=0,eventCount=0;

const $=id=>document.getElementById(id);
function $$(sel){return document.querySelectorAll(sel)}

/* ═══ restore persisted state ═══ */
(function(){
 try{
  const saved=localStorage.getItem('aiviber-state');
  if(saved){const s=JSON.parse(saved);activeTab=s.tab||'auto';currentMode=s.mode||'aiviber'}
 }catch(_){}
})();
function _persist(){
 try{localStorage.setItem('aiviber-state',JSON.stringify({tab:activeTab,mode:currentMode}))}catch(_){}
}
/* ═══ discuss session persistence ═══ */
function _saveDiscuss(topic,rounds,turns){
 try{localStorage.setItem('aiviber-discuss',JSON.stringify({topic:topic,rounds:rounds,turns:turns,time:Date.now()}))}catch(_){}
}
function _loadDiscuss(){
 try{
  const raw=localStorage.getItem('aiviber-discuss');
  if(!raw)return null;
  const s=JSON.parse(raw);
  // expire after 30 minutes
  if(Date.now()-s.time>1800000)return null;
  return s;
 }catch(_){return null;}
}
function _appendTurn(turn){
 // add a turn to the persisted discuss session
 const s=_loadDiscuss();
 if(s){s.turns.push(turn);_saveDiscuss(s.topic,s.rounds,s.turns)}
}
function _restoreDiscussFeed(){
 const s=_loadDiscuss();
 if(!s)return;
 $('discuss-topic').value=s.topic||'';
 $('discuss-rounds').value=s.rounds||'2';
 const feed=$('discuss-feed');
 feed.innerHTML='';
 s.turns.forEach(function(ev){
  const d=document.createElement('div');
  let cls='card done ';
  if(ev.speaker&&ev.speaker.includes('提案'))cls+='proposer';
  else if(ev.speaker&&(ev.speaker.includes('怀疑')||ev.speaker.includes('PI')))cls+='skeptic';
  else if(ev.speaker&&ev.speaker.includes('复核'))cls+='reviewer';
  else cls+='human';
  d.className=cls;
  d.innerHTML='<div class="head"><span class="who">'+(ev.speaker||'')+'</span><span class="tag">'+(ev.model||'')+'</span></div>'
   +'<div class="body">'+escapeHtml(ev.text||ev.error||'')+'</div>';
  feed.appendChild(d);
 });
}
/* apply restored mode visuals on load */
(function(){
 const btn=$('modeToggle'),banner=$('mode-banner');
 btn.className='mode-toggle '+currentMode;
 btn.innerHTML='<span class="mode-dot"></span><span class="mode-label">'+(currentMode==='vibe'?'Vibe':'AiViber')+'</span>';
 banner.className=currentMode==='vibe'?'vibe-mode':'aiviber-mode';
 if(currentMode==='aiviber'){
  banner.textContent='AiViber 模式 — Claude Code 执行 + DeepSeek 审查。AI 监督 AI，你站在回路之上。';
  $('liveDot').classList.add('on');
 }
})();
/* restore tab on load */
(function(){
 const tab=activeTab;
 $$('.tab-btn').forEach(b=>b.classList.toggle('active',b.dataset.tab===tab));
 $$('.panel').forEach(p=>p.classList.toggle('active',p.id==='panel-'+tab));
 if(tab==='monitor'){connectMonitor();$('stripText').textContent='监视标签 — 实时显示 Claude Code  DeepSeek 对话';}
 else if(tab==='discuss'){$('stripText').textContent='讨论标签 — 多 AI 学术攻防';_restoreDiscussFeed();}
 else if(tab==='vibe'){$('stripText').textContent='执行标签 — AI 用真实工具干事';}
 else if(tab==='auto'){$('stripText').textContent='自治标签 — 全制度执法的自主执行';}
})();

/* ═══ scroll ═══ */
window.addEventListener('scroll',function(){
 const near=(window.innerHeight+window.scrollY)>=document.body.scrollHeight-100;
 if(!near){userScrolled=true;lastScroll=Date.now()}else userScrolled=false;
},{passive:true});
function smartScroll(){
 if(userScrolled&&Date.now()-lastScroll<600)return;
 if(userScrolled)return;
 window.scrollTo({top:document.body.scrollHeight,behavior:'auto'});
}

/* ═══ mode toggle ═══ */
function toggleMode(){
 currentMode = currentMode==='vibe'?'aiviber':'vibe';
 _persist();
 const btn=$('modeToggle'), banner=$('mode-banner');
 btn.className='mode-toggle '+currentMode;
 btn.innerHTML='<span class="mode-dot"></span><span class="mode-label">'+(currentMode==='vibe'?'Vibe':'AiViber')+'</span>';
 banner.className=currentMode==='vibe'?'vibe-mode':'aiviber-mode';
 if(currentMode==='vibe'){
  banner.textContent='Vibe 模式 — 你和 Claude Code 直接协作。需要 AI 监督 AI 时，点右上角切换到 AiViber 模式。';
  $('liveDot').classList.remove('on');
 }else{
  banner.textContent='AiViber 模式 — Claude Code 执行 + DeepSeek 审查。AI 监督 AI，你站在回路之上。';
  $('liveDot').classList.add('on');
  if(activeTab==='monitor')connectMonitor();
 }
}

/* ═══ tabs ═══ */
function switchTab(tab){
 stopStream();
 activeTab=tab;
 _persist();
 $$('.tab-btn').forEach(b=>b.classList.toggle('active',b.dataset.tab===tab));
 $$('.panel').forEach(p=>p.classList.toggle('active',p.id==='panel-'+tab));
 $('liveDot').classList.toggle('on',tab==='monitor'||eventCount>0);
 if(tab==='monitor'){connectMonitor();$('stripText').textContent='监视标签 — 实时显示 Claude Code  DeepSeek 对话';}
 else if(tab==='discuss'){$('stripText').textContent='讨论标签 — 多 AI 学术攻防';_restoreDiscussFeed();}
 else if(tab==='vibe'){$('stripText').textContent='执行标签 — AI 用真实工具干事';}
 else if(tab==='auto'){$('stripText').textContent='自治标签 — 全制度执法的自主执行';
  if(!$('auto-exec-model').dataset.loaded){$('auto-exec-model').dataset.loaded='1';loadAutoModels();}}
}

function stopStream(){
 if(evtSource){evtSource.close();evtSource=null;}
 if(currentCard){currentCard.classList.remove('streaming');currentCard=null;}
 $$('.btn-stop').forEach(b=>b.style.display='none');
 $$('.btn-primary').forEach(b=>b.disabled=false);
}

/* ═══ SSE helpers ═══ */
function sseConnect(url,onMsg){
 stopStream();
 evtSource=new EventSource(url);
 evtSource.onmessage=function(e){try{onMsg(JSON.parse(e.data))}catch(_){}};
 evtSource.onerror=function(e){
  if(evtSource&&evtSource.readyState===2) return; // closed
 };
}

/* ═══════════ MONITOR ═══════════ */
function connectMonitor(){
 sseConnect('/api/monitor/stream',function(ev){
  eventCount++;
  $('stripStats').textContent='事件: '+eventCount;
  const feed=$('monitor-feed');
  // remove placeholder
  const ph=feed.querySelector('div[style]');
  if(ph)ph.remove();

  // session banners
  if(ev.type==='session_start'){
   const b=document.createElement('div');b.className='banner info';
   b.textContent='▶ '+ev.content;feed.appendChild(b);return;
  }
  if(ev.type==='session_end'){
   const b=document.createElement('div');b.className='banner ok';
   b.textContent='✓ '+ev.content;feed.appendChild(b);return;
  }
  if(ev.type==='supervisor_decision'){
   const ok=(ev.content||'').toUpperCase().includes('APPROVED');
   const b=document.createElement('div');b.className='banner '+(ok?'ok':'rev');
   b.textContent=(ok?'✓ 审查通过':'⚠ 需要修改')+' — '+(ev.content||'');
   feed.appendChild(b);return;
  }
  if(ev.type==='round_complete'){
   const el=document.createElement('div');
   el.style.cssText='text-align:center;color:var(--mut);font-size:11px;padding:4px 0';
   el.textContent='—— '+ev.content+' ——';feed.appendChild(el);return;
  }

  const d=document.createElement('div');
  let cls='card ';
  if(ev.actor==='claude')cls+='claude';
  else if(ev.actor==='deepseek')cls+='deepseek';
  const icons={claude:'Claude Code (执行)',deepseek:'DeepSeek (审查)',human:'人类',system:'系统'};
  const colors={claude:'var(--accent)',deepseek:'var(--purple)',human:'var(--green)',system:'var(--mut)'};
  d.className=cls;
  d.innerHTML='<div class="head"><span class="who" style="color:'+(colors[ev.actor]||colors.system)+'">'
   +(icons[ev.actor]||ev.actor)+'</span><span class="ts">'+ev.ts+'</span></div><div class="body">'
   +escapeHtml(ev.content||'')+'</div>';
  feed.appendChild(d);
  smartScroll();
 });
}

/* ═══════════ DISCUSS ═══════════ */
function startDiscuss(){
 const topic=$('discuss-topic').value.trim();if(!topic)return;
 const rounds=$('discuss-rounds').value;
 $('discuss-start').disabled=true;$('discuss-stop').style.display='';
 $('discuss-feed').innerHTML='<div class="card human" style="text-align:center;color:var(--mut)">⏳ 正在连接 AI 面板…（DeepSeek 生成研究方案约需 30-60 秒，请耐心等待）</div>';currentCard=null;
 _saveDiscuss(topic,rounds,[]);

 sseConnect('/api/discuss/stream?topic='+encodeURIComponent(topic)+'&rounds='+rounds,function(ev){
  if(ev.type==='done'){$('discuss-stop').style.display='none';$('discuss-start').disabled=false;if(currentCard){currentCard.classList.remove('streaming');currentCard=null;}return;}
  if(ev.type==='error'){
   const d=document.createElement('div');
   d.className='card gate';d.innerHTML='<div class="body">❌ 错误: '+escapeHtml(ev.message||'未知错误')+'</div>';
   $('discuss-feed').appendChild(d);smartScroll();return;
  }
  if(ev.type==='status'){
   const d=document.createElement('div');
   d.className='card human';d.innerHTML='<div class="body">⚠️ '+escapeHtml(ev.message||'')+'</div>';
   $('discuss-feed').appendChild(d);smartScroll();return;
  }
  if(ev.type==='turn_start'){
   // remove placeholder
   const ph=$('discuss-feed').querySelector('.card.human');
   if(ph&&ph.textContent.includes('正在连接'))ph.remove();
   // create streaming card
   const d=document.createElement('div');
   let cls='card streaming ';
   if(ev.speaker.includes('提案'))cls+='proposer';
   else if(ev.speaker.includes('怀疑')||ev.speaker.includes('PI'))cls+='skeptic';
   else if(ev.speaker.includes('复核'))cls+='reviewer';
   else cls+='human';
   d.className=cls;
   d.innerHTML='<div class="head"><span class="who">'+ev.speaker+'</span><span class="tag">'+ev.model+'</span><span class="live-dot"></span></div>'
    +'<div class="body"></div>';
   $('discuss-feed').appendChild(d);
   currentCard=d;
   smartScroll();return;
  }
  if(ev.type==='chunk'){
   if(currentCard){
    const body=currentCard.querySelector('.body');
    if(body){body.textContent+=ev.text;}
    smartScroll();
   }return;
  }
  if(ev.type==='turn'){
   if(currentCard){
    currentCard.classList.remove('streaming');
    currentCard.classList.add('done');
    const dot=currentCard.querySelector('.live-dot');
    if(dot)dot.remove();
    // use the final text from server (trimmed) to fix any streaming glitches
    if(ev.text&&!ev.error){
     const body=currentCard.querySelector('.body');
     if(body)body.textContent=ev.text;
    }
    _appendTurn({speaker:ev.speaker,model:ev.model,text:ev.text||'',error:ev.error||''});
    currentCard=null;
   }else{
    // fallback: create card from scratch
    const d=document.createElement('div');
    let cls='card done ';
    if(ev.speaker.includes('提案'))cls+='proposer';
    else if(ev.speaker.includes('怀疑')||ev.speaker.includes('PI'))cls+='skeptic';
    else if(ev.speaker.includes('复核'))cls+='reviewer';
    else cls+='human';
    d.className=cls;
    d.innerHTML='<div class="head"><span class="who">'+ev.speaker+'</span><span class="tag">'+ev.model+'</span></div>'
     +'<div class="body">'+escapeHtml(ev.error?'(error: '+ev.error+')':(ev.text||''))+'</div>';
    $('discuss-feed').appendChild(d);
   }
   smartScroll();
  }
 });
 $('discuss-stop').onclick=stopStream;
}

/* ═══════════ VIBE ═══════════ */
function startVibe(){
 const task=$('vibe-task').value.trim();if(!task)return;
 $('vibe-start').disabled=true;$('vibe-stop').style.display='';
 $('vibe-feed').innerHTML='';currentCard=null;

 sseConnect('/api/vibe/stream?task='+encodeURIComponent(task),function(ev){
  vibeRender(ev,'vibe-feed');
  if(ev.type==='done'||ev.type==='error'){$('vibe-stop').style.display='none';$('vibe-start').disabled=false;}
 });
 $('vibe-stop').onclick=stopStream;
}

/* ═══════════ AUTO ═══════════ */
function loadAutoModels(){
 const ex=$('auto-exec-model'), sup=$('auto-sup-model');
 ex.innerHTML='<option>加载中…</option>'; sup.innerHTML='<option>加载中…</option>';
 fetch('/api/models').then(r=>r.json()).then(d=>{
  if(!d.available||!d.models||!d.models.length){
   ex.innerHTML='<option value="">（默认）</option>'; sup.innerHTML='<option value="">（默认）</option>';
   return;
  }
  const saved=JSON.parse(localStorage.getItem('aiviber-auto-models')||'{}');
  const exDef=saved.executor||(d.defaults&&d.defaults.executor)||'';
  const supDef=saved.supervisor||(d.defaults&&d.defaults.supervisor)||'';
  ex.innerHTML=''; sup.innerHTML='';
  d.models.forEach(m=>{
   const o1=document.createElement('option');o1.value=m.id;o1.textContent=m.id+(m.tool_call?'':' (无工具)');
   if(m.id===exDef)o1.selected=true; ex.appendChild(o1);
   const o2=document.createElement('option');o2.value=m.id;o2.textContent=m.id;
   if(m.id===supDef)o2.selected=true; sup.appendChild(o2);
  });
 }).catch(()=>{ex.innerHTML='<option value="">（默认）</option>';sup.innerHTML='<option value="">（默认）</option>';});
}
async function startAuto(directive){
 const task=$('auto-task').value.trim();if(!task)return;
 const project=$('auto-project').value.trim();
 // Guard against double-start: if this project is already running in the
 // background (e.g. after a browser reconnect), warn instead of racing it.
 if(!directive){
  try{
   const a=await fetch('/api/auto/active?project='+encodeURIComponent(project||'project')).then(r=>r.json());
   if(a&&a.active){
    if(!confirm('项目「'+(project||'project')+'」正在后台运行中。\n\n确定要再启动一次吗？（可能与正在运行的会话冲突，不建议）\n\n建议：换个项目名，或等它停下。')) {$('auto-start').disabled=false;return;}
   }
  }catch(_){}
 }
 const exModel=$('auto-exec-model').value||'';
 const supModel=$('auto-sup-model').value||'';
 try{localStorage.setItem('aiviber-auto-models',JSON.stringify({executor:exModel,supervisor:supModel}))}catch(_){}
 $('auto-start').disabled=true;$('auto-stop').style.display='';
 if(!directive){$('auto-feed').innerHTML='';currentCard=null;}
 let url='/api/auto/stream?task='+encodeURIComponent(task)+'&project='+encodeURIComponent(project)
   +'&executor_model='+encodeURIComponent(exModel)+'&supervisor_model='+encodeURIComponent(supModel);
 if(directive)url+='&directive='+encodeURIComponent(directive);
 const cq=($('auto-cq')&&$('auto-cq').value.trim())||'';
 const pc=($('auto-pc')&&$('auto-pc').value.trim())||'';
 const fld=($('auto-field')&&$('auto-field').value.trim())||'';
 if(cq)url+='&central_question='+encodeURIComponent(cq);
 if(pc)url+='&primary_claim='+encodeURIComponent(pc);
 if(fld)url+='&field='+encodeURIComponent(fld);
 sseConnect(url,function(ev){
  vibeRender(ev,'auto-feed');
  if(ev.type==='done'||ev.type==='error'){$('auto-stop').style.display='none';$('auto-start').disabled=false;}
 });
 $('auto-stop').onclick=stopStream;
}
/* Human-on-the-loop: respond to a paused escalation from within the page. */
/* ═══ in-page modal text input (replaces native prompt) ═══ */
function askText(title,placeholder){
 return new Promise(resolve=>{
  const ov=document.createElement('div');ov.className='modal-overlay';
  ov.innerHTML='<div class="modal-box">'
   +'<div class="modal-title">'+escapeHtml(title)+'</div>'
   +'<textarea class="modal-input" placeholder="'+escapeHtml(placeholder||'')+'"></textarea>'
   +'<div class="modal-actions"><button class="hitl-btn abort" data-act="cancel">取消</button>'
   +'<button class="hitl-btn approve" data-act="ok">确定</button></div></div>';
  document.body.appendChild(ov);
  const ta=ov.querySelector('.modal-input');ta.focus();
  function close(val){ov.remove();resolve(val);}
  ov.querySelector('[data-act="cancel"]').onclick=()=>close(null);
  ov.querySelector('[data-act="ok"]').onclick=()=>close(ta.value.trim());
  ov.onclick=e=>{if(e.target===ov)close(null);};
  ta.addEventListener('keydown',e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey))close(ta.value.trim());if(e.key==='Escape')close(null);});
 });
}
async function resumeAuto(approve){
 let directive='';
 if(approve===false){
  // abort: just record the human chose to stop; do not resume.
  const fb=$('auto-feed');const d=document.createElement('div');d.className='card';
  d.style.cssText='border-left:3px solid var(--mut)';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--mut)">⛔ 已中止</span></div>'
   +'<div class="body">你选择不继续该升级点。项目已保存，可稍后从「我的项目」继续。</div>';
  fb.appendChild(d);smartScroll();return;
 }
 if(approve==='directive'){
  directive=(await askText('给 AI 的指示','它会据此继续推进（Ctrl+Enter 确定，Esc 取消）')||'').trim();
  if(!directive)return;
 }else{
  directive='已审阅并批准，请按计划继续推进下一步。';
 }
 startAuto(directive);
}

/* ═══════════ shared renderer (vibe + auto) ═══════════ */
function vibeRender(ev,feedId){
 const feed=$(feedId);
 // remove placeholder
 const ph=feed.querySelector('div[style]');
 if(ph&&ev.type!=='status')ph.remove();

 if(ev.type==='status'){
  let extra=ev.workspace?('  · 工作区: '+ev.workspace):'';
  if(ev.persistent)extra+='  · 💾 持久项目:'+(ev.project_id||'');
  if(ev.executor_model)extra+='  · 执行:'+ev.executor_model+' / 审查:'+(ev.supervisor_model||'?');
  $('stripText').textContent=(ev.message||'')+extra;
  return;
 }
 if(ev.type==='resumed'){
  const d=document.createElement('div');d.className='card';
  d.style.cssText='border-left:3px solid var(--accent);background:#0c1824';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--accent)">🔄 接续已有项目</span></div>'
   +'<div class="body">'+escapeHtml(ev.message||'')+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='round_start'){
  const el=document.createElement('div');el.style.cssText='text-align:center;color:var(--mut);font-size:11px;padding:4px 0';
  el.textContent='—— 第 '+ev.round+' 轮 · '+(ev.phase==='executor'?'执行者':'审查者')+' ——';
  feed.appendChild(el);return;
 }
 if(ev.type==='tool_call'){
  const sc=feed.querySelector('.card.streaming');if(sc)sc.classList.remove('streaming');
  const d=document.createElement('div');d.className='card tool';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--orange)">🔧 '+ev.name+'</span></div>'
   +'<div class="body"><pre>'+escapeHtml(JSON.stringify(ev.args||{},null,2).slice(0,1500))+'</pre></div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='tool_result'){
  const d=document.createElement('div');d.className='card tool-result';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--mut)">📋 结果: '+ev.name+'</span></div>'
   +'<div class="body">'+escapeHtml((ev.result||'').slice(0,3000))+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='gate_blocked'){
  const d=document.createElement('div');d.className='card gate';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--red)">🚫 权限门拦截: '+ev.tool+'</span></div>'
   +'<div class="body">级别: '+ev.level+' — '+escapeHtml(ev.reason||'')+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='text_delta'){
  // live token-by-token rendering of the model's text
  let card=feed.querySelector('.card.streaming');
  if(!card){
   card=document.createElement('div');card.className='card streaming';
   card.innerHTML='<div class="head"><span class="who" style="color:var(--accent)">✍️ 执行者输出中…</span></div>'
     +'<div class="body" data-stream=""></div>';
   feed.appendChild(card);
  }
  const b=card.querySelector('.body');
  b.dataset.stream=(b.dataset.stream||'')+ev.text;
  b.textContent=b.dataset.stream;
  smartScroll();return;
 }
 if(ev.type==='executor_done'){
  // If we streamed the text live, just finalize that card's header (no dup).
  const sc=feed.querySelector('.card.streaming');
  if(sc){
   sc.classList.remove('streaming');
   const who=sc.querySelector('.who');
   if(who)who.textContent='✓ 执行者总结 ('+ev.tools_used+' tools)';
   smartScroll();return;
  }
  // No streamed text (e.g. tool-only turn): show the summary card.
  const d=document.createElement('div');d.className='card';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--accent)">✓ 执行者总结 ('+ev.tools_used+' tools)</span></div>'
   +'<div class="body">'+escapeHtml((ev.summary||'').slice(0,4000))+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='decision_request'){
  const opts=(ev.options||[]).map(o=>'  · ['+escapeHtml(o.id)+'] '+escapeHtml(o.desc)).join('<br>');
  const d=document.createElement('div');d.className='card';
  d.style.cssText='border-left:3px solid var(--orange)';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--orange)">🔀 决策岔路口：求裁决</span></div>'
   +'<div class="body"><b>'+escapeHtml(ev.decision||'')+'</b>'
   +(opts?('<br>候选方案：<br>'+opts):'')
   +(ev.recommended?('<br><span style="color:var(--mut);font-size:11px">执行者推荐：'+escapeHtml(ev.recommended)+'</span>'):'')
   +(ev.reversibility?('<br><span style="color:var(--mut);font-size:11px">可逆性：'+escapeHtml(ev.reversibility)+'</span>'):'')
   +'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='decision_verdict'){
  const map={'AUTO_DECIDE':['✅ 自动裁定（低风险）','#3a3'],
             'REQUEST_EVIDENCE':['📑 需补证据再定','var(--orange)'],
             'ESCALATE_HUMAN':['🛑 升级人工裁决','var(--red)']};
  const m=map[ev.triage]||['裁决',ev.triage];
  const d=document.createElement('div');d.className='card review-card';
  let body='<b>'+escapeHtml(ev.decision||'')+'</b>';
  if(ev.level)body+='  <span style="color:var(--mut);font-size:11px">权限'+escapeHtml(ev.level)+'</span>';
  if(ev.supervisor)body+='<br>审查者：'+escapeHtml(ev.supervisor);
  if(ev.missing)body+='<br><span style="color:var(--orange);font-size:11px">缺失证据：'+escapeHtml(ev.missing)+'</span>';
  if(ev.reason)body+='<br><span style="color:var(--red);font-size:11px">'+escapeHtml(ev.reason)+'</span>';
  d.innerHTML='<div class="head"><span class="who" style="color:'+m[1]+'">'+m[0]+'</span></div>'
   +'<div class="body">'+body+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='verify_start'){
  const d=document.createElement('div');d.className='card';
  d.style.cssText='border-left:3px solid var(--purple)';
  let body=escapeHtml(ev.statement||'');
  if(ev.evidence_present&&ev.evidence_present.length)
   body+='<br><span style="color:var(--green);font-size:11px">✓ 证据文件存在：'+escapeHtml(ev.evidence_present.join('、'))+'</span>';
  if(ev.evidence_missing&&ev.evidence_missing.length)
   body+='<br><span style="color:var(--red);font-size:11px">⚠ 引用的证据文件不存在（按缺失处理）：'+escapeHtml(ev.evidence_missing.join('、'))+'</span>';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--purple)">🔬 独立复核中…'
   +(ev.high_risk?' <span style="color:var(--red)">[高风险结论]</span>':'')+'</span></div>'
   +'<div class="body">'+body+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='inputs_available'){
  const files=(ev.files||[]).map(f=>'  · inputs/'+escapeHtml(f)).join('<br>');
  const d=document.createElement('div');d.className='card';
  d.style.cssText='border-left:3px solid var(--green)';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--green)">📂 检测到实验结果（'+(ev.count||0)+' 个）</span></div>'
   +'<div class="body">'+escapeHtml(ev.message||'')+(files?('<br>'+files):'')+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='plan_state'){
  let card=feed.querySelector('.plan-card');
  if(!card){card=document.createElement('div');card.className='card plan-card';
   card.style.cssText='border-left:3px solid var(--accent)';
   feed.insertBefore(card,feed.firstChild);}
  if(!ev.has_plan){
   card.innerHTML='<div class="head"><span class="who" style="color:var(--accent)">🗺 研究计划</span></div>'
    +'<div class="body">'+escapeHtml(ev.message||'尚无计划')+'</div>';
   return;
  }
  const steps=(ev.stages||[]).map(s=>{
   const cls=s.done?'done':(s.current?'current':'');
   const mark=s.done?'✓':(s.current?'▶':'');
   const hh=s.needs_human?'<span class="human-tag">你来跑</span>':'';
   return '<div class="plan-step '+cls+'"><span class="ic">'+mark+'</span>'
     +'<span class="lbl">'+escapeHtml(s.title)+'</span>'+hh+'</div>';
  }).join('');
  const pg=ev.progress||[0,0];
  const pct=pg[1]?Math.round(pg[0]/pg[1]*100):0;
  card.innerHTML='<div class="head"><span class="who" style="color:var(--accent)">🗺 研究计划 '+pg[0]+'/'+pg[1]
   +(ev.finished?' · 全部完成 ✓':'')+'</span></div>'
   +'<div class="body"><div class="progress-mini"><i style="width:'+pct+'%"></i></div>'+steps+'</div>';
  // also surface stage progress in the top status strip (global sense of where we are)
  const cur=(ev.stages||[]).find(s=>s.current);
  $('stripText').textContent='研究计划 '+pg[0]+'/'+pg[1]+'（'+pct+'%）'
   +(ev.finished?' · 全部完成 ✓':(cur?(' · 当前：'+cur.title):''));
  smartScroll();return;
 }
 if(ev.type==='plan_created'){
  const d=document.createElement('div');d.className='card';
  d.style.cssText='border-left:3px solid var(--accent)';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--accent)">🗺 研究计划已确定</span></div>'
   +'<div class="body">'+escapeHtml(ev.message||'')+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='stage_completed'){
  const human=ev.handoff==='human';
  const d=document.createElement('div');d.className='card';
  d.style.cssText='border-left:3px solid '+(human?'var(--orange)':'#3a3');
  d.innerHTML='<div class="head"><span class="who" style="color:'+(human?'var(--orange)':'#3a3')+'">'
   +(human?'⏸ 阶段交付（等你跑实验）':'✓ 阶段完成')+'：'+escapeHtml(ev.title||'')+'</span></div>'
   +'<div class="body">'+escapeHtml(ev.message||'')+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='stage_blocked'){
  const d=document.createElement('div');d.className='card';
  d.style.cssText='border-left:3px solid var(--orange)';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--orange)">⟳ 阶段复核未通过：'+escapeHtml(ev.title||'')+'</span></div>'
   +'<div class="body">'+escapeHtml(ev.message||'')+(ev.review?('<br><span style="color:var(--mut);font-size:11px">'+escapeHtml(ev.review)+'</span>'):'')+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='verify_result'){
  const map={'PROCEED':['✅ 独立复核通过','#3a3'],
             'CORRECTION':['🔁 独立复核要求修正','var(--orange)'],
             'ESCALATION':['🛑 独立复核升级人工','var(--red)']};
  const m=map[ev.disposition]||['独立复核',ev.disposition];
  const d=document.createElement('div');d.className='card review-card';
  let body='裁定: '+escapeHtml(ev.verdict||'')+'  ·  '+escapeHtml(ev.statement||'');
  if(ev.falsification_condition)body+='<br><span style="color:var(--mut);font-size:11px">可证伪条件: '+escapeHtml(ev.falsification_condition)+'</span>';
  if(ev.reason)body+='<br><span style="color:var(--red);font-size:11px">'+escapeHtml(ev.reason)+'</span>';
  d.innerHTML='<div class="head"><span class="who" style="color:'+m[1]+'">'+m[0]+'</span></div>'
   +'<div class="body">'+body+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='review'){
  const ok=(ev.content||'').toUpperCase().startsWith('APPROVED');
  const d=document.createElement('div');d.className='card review-card';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--purple)">🔍 审查者: '+(ok?'通过 ✓':'需修改')+'</span></div>'
   +'<div class="body">'+escapeHtml(ev.content||'')+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='done'){
  const b=document.createElement('div');b.className='banner '+(ev.ok?'ok':'rev');
  b.textContent=(ev.ok?'✓ ':'⚠ ')+(ev.message||'');
  feed.appendChild(b);return;
 }
 if(ev.type==='escalation'){
  const d=document.createElement('div');d.className='card gate';
  let html='<div class="head"><span class="who" style="color:var(--red)">⚠ 需要人工决策</span></div>'
   +'<div class="body">'+escapeHtml(ev.message||ev.reason||'')
   +'<br><span style="color:var(--mut);font-size:11px">'+escapeHtml(ev.reason||'')+' (级别: '+(ev.level||'P3')+')</span>';
  // Human-on-the-loop controls — only on the Auto tab feed.
  if(feedId==='auto-feed'){
   html+='<div class="hitl-actions">'
    +'<button class="hitl-btn approve" onclick="resumeAuto(true)">✅ 批准继续</button>'
    +'<button class="hitl-btn direct" onclick="resumeAuto(\'directive\')">✋ 给指示后继续</button>'
    +'<button class="hitl-btn abort" onclick="resumeAuto(false)">⛔ 中止</button></div>';
  }
  html+='</div>';
  d.innerHTML=html;
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='human_directive'){
  const d=document.createElement('div');d.className='card';
  d.style.cssText='border-left:3px solid var(--green)';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--green)">🧭 收到你的指示</span></div>'
   +'<div class="body">'+escapeHtml(ev.message||ev.directive||'')+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='constitution'){
  const d=document.createElement('div');d.className='card';
  d.style.cssText='border-left:3px solid var(--purple);background:#140f1f';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--purple)">📜 项目宪法已锚定</span></div>'
   +'<div class="body">'+escapeHtml(ev.message||'')
   +'<br><span style="color:var(--mut);font-size:11px">核心问题：'+escapeHtml(ev.central_question||'')+'</span>'
   +'<br><span style="color:var(--mut);font-size:11px">核心主张：'+escapeHtml(ev.primary_claim||'')+'</span></div>';
  feed.appendChild(d);smartScroll();return;
 }
 if(ev.type==='usage'){
  // sticky usage dashboard at the top of the auto feed
  let card=feed.querySelector('.usage-card');
  if(!card){card=document.createElement('div');card.className='card usage-card';
   card.style.cssText='border-left:3px solid var(--cyan)';feed.insertBefore(card,feed.firstChild);}
  const mc=ev.model_calls||{};
  const chips=[['执行者',mc.executor||0,'var(--accent)'],['审查者',mc.supervisor||0,'var(--purple)'],
               ['复核',mc.verifier||0,'var(--cyan)']]
   .map(c=>'<span class="usage-chip" style="border-color:'+c[2]+';color:'+c[2]+'">'+c[0]+' '+c[1]+'</span>').join('');
  const tok=(ev.total_tokens!=null)?(ev.total_tokens.toLocaleString()+' tokens'):'token 用量：中转未提供';
  card.innerHTML='<div class="head"><span class="who" style="color:var(--cyan)">📊 用量</span>'
   +'<span class="ts">共 '+(ev.total_calls||0)+' 次模型调用 · '+(ev.tools_called||0)+' 次工具</span></div>'
   +'<div class="body"><div class="usage-chips">'+chips+'</div>'
   +'<div style="font-size:11px;color:var(--mut);margin-top:6px">'+escapeHtml(tok)
   +'　·　预算上限 $'+(ev.budget_limit!=null?ev.budget_limit:'?')+'</div></div>';
  smartScroll();return;
 }
 if(ev.type==='round_phase'){
  const el=document.createElement('div');el.style.cssText='text-align:center;color:var(--mut);font-size:11px;padding:4px 0';
  el.textContent='—— '+escapeHtml(ev.message||('第 '+(ev.round||'?')+' 轮 · 审查'))+' ——';
  feed.appendChild(el);smartScroll();return;
 }
 if(ev.type==='warning'){
  const d=document.createElement('div');d.className='card';
  d.style.cssText='border-left:3px solid var(--orange)';
  d.innerHTML='<div class="head"><span class="who" style="color:var(--orange)">⚠ 提示</span></div>'
   +'<div class="body">'+escapeHtml(ev.message||'')+'</div>';
  feed.appendChild(d);smartScroll();return;
 }
}

function escapeHtml(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}

/* ═══ project progress report ═══ */
function showReport(){
 const project=($('auto-project').value||'').trim();
 const feed=$('auto-feed');
 let card=feed.querySelector('.report-card');
 if(!card){card=document.createElement('div');card.className='card report-card';
  card.style.cssText='border-left:3px solid var(--cyan)';feed.insertBefore(card,feed.firstChild);}
 card.innerHTML='<div class="head"><span class="who" style="color:var(--cyan)">📄 进展报告</span></div><div class="body">加载中…</div>';
 fetch('/api/report?project='+encodeURIComponent(project)).then(r=>r.json()).then(d=>{
  const md=(d&&d.markdown)?d.markdown:(d&&d.error?('加载失败: '+d.error):'无内容');
  card.querySelector('.body').textContent=md;
 }).catch(e=>{card.querySelector('.body').textContent='加载失败: '+e;});
}

/* ═══ project picker ═══ */
function showProjects(){
 const feed=$('auto-feed');
 let card=feed.querySelector('.projects-card');
 if(!card){card=document.createElement('div');card.className='card projects-card';
  card.style.cssText='border-left:3px solid var(--accent2)';feed.insertBefore(card,feed.firstChild);}
 card.innerHTML='<div class="head"><span class="who" style="color:var(--accent2)">📁 我的项目</span></div><div class="body">加载中…</div>';
 fetch('/api/projects').then(r=>r.json()).then(d=>{
  const ps=(d&&d.projects)||[];
  const body=card.querySelector('.body');
  if(!ps.length){body.textContent='还没有持久化的项目。在下面输入项目名并执行，即可创建第一个。';return;}
  body.innerHTML=ps.map(p=>{
   const pg=p.progress||[0,0];
   const pct=pg[1]?Math.round(pg[0]/pg[1]*100):0;
   const stage=p.finished?'全部完成 ✓':(p.current_stage?('当前：'+escapeHtml(p.current_stage)):'未开始计划');
   return '<div class="proj-item" onclick="pickProject(\''+encodeURIComponent(p.name)+'\')">'
     +'<div style="display:flex;justify-content:space-between;align-items:center">'
     +'<b style="color:var(--txt-hi)">'+escapeHtml(p.name)+'</b>'
     +'<span style="font-size:11px;color:var(--mut)">'+pg[0]+'/'+pg[1]+' · '+p.events+' 事件</span></div>'
     +'<div class="progress-mini" style="margin:5px 0 3px"><i style="width:'+pct+'%"></i></div>'
     +'<div style="font-size:11px;color:var(--mut)">'+stage+'</div></div>';
  }).join('');
 }).catch(e=>{card.querySelector('.body').textContent='加载失败: '+e;});
}
function pickProject(name){
 $('auto-project').value=decodeURIComponent(name);
 $('auto-project').focus();
}

/* ═══ assemble + preview/download the paper draft ═══ */
function exportPaper(){
 const project=($('auto-project').value||'').trim();
 const feed=$('auto-feed');
 let card=feed.querySelector('.paper-card');
 if(!card){card=document.createElement('div');card.className='card paper-card';
  card.style.cssText='border-left:3px solid var(--purple)';feed.insertBefore(card,feed.firstChild);}
 card.innerHTML='<div class="head"><span class="who" style="color:var(--purple)">📝 论文初稿</span></div><div class="body">拼装中…</div>';
 fetch('/api/paper?project='+encodeURIComponent(project)).then(r=>r.json()).then(d=>{
  const md=(d&&d.markdown)?d.markdown:(d&&d.error?('拼装失败: '+d.error):'无内容');
  const dl='/api/paper?download=1&project='+encodeURIComponent(project);
  card.querySelector('.body').innerHTML=
   '<div style="margin-bottom:8px"><a href="'+dl+'" class="hitl-btn direct" style="text-decoration:none" download>⬇ 下载 .md</a></div>'
   +'<pre style="max-height:420px;overflow:auto">'+escapeHtml(md)+'</pre>';
 }).catch(e=>{card.querySelector('.body').textContent='拼装失败: '+e;});
}

/* ═══ upload experiment results into inputs/ ═══ */
function uploadInputs(files){
 if(!files||!files.length)return;
 const project=($('auto-project').value||'').trim();
 const feed=$('auto-feed');
 const card=document.createElement('div');card.className='card';
 card.style.cssText='border-left:3px solid var(--green)';
 card.innerHTML='<div class="head"><span class="who" style="color:var(--green)">📤 上传实验结果到 inputs/</span></div><div class="body">上传中…</div>';
 feed.insertBefore(card,feed.firstChild);
 const body=card.querySelector('.body');
 const done=[];
 const arr=Array.from(files);
 Promise.all(arr.map(f=>
  fetch('/api/upload?project='+encodeURIComponent(project)+'&filename='+encodeURIComponent(f.name),
        {method:'POST',body:f}).then(r=>r.json()).then(d=>{
   done.push(d.ok?('✓ '+d.filename+' ('+d.size+' 字节)'):('✗ '+f.name+': '+(d.error||'失败')));
  }).catch(e=>done.push('✗ '+f.name+': '+e))
 )).then(()=>{
  body.innerHTML=done.map(escapeHtml).join('<br>')
   +'<br><span style="color:var(--mut);font-size:11px">结果已放入 inputs/，点「▶ 继续推进」让 AI 读取真实数据进入分析阶段。</span>';
  smartScroll();
 });
}
</script>
</body></html>
"""


# ═══════════════════════════════════════════════════════════════════════════
# HTTP handler — routes /api/<tab>/* to the appropriate backend
# ═══════════════════════════════════════════════════════════════════════════

def _send_sse(wfile, stream):
    try:
        for ev in stream.events():
            wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
            wfile.flush()
    except (BrokenPipeError, ConnectionResetError, OSError):
        pass


def _make_handler():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a): pass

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

        def _sse(self, stream):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            _send_sse(self.wfile, stream)

        def do_POST(self):
            p = urlparse(self.path).path
            q = parse_qs(urlparse(self.path).query)
            if p == "/api/upload":
                # Upload an experiment-result file into <workspace>/inputs/ so the
                # user doesn't have to find a hidden folder and drag files in.
                # Body = raw file bytes; project + filename in the query string.
                project = (q.get("project", [""])[0]).strip()
                filename = (q.get("filename", [""])[0]).strip()
                try:
                    import os as _os

                    from dual_ai_orchestrator.app.autonomous import _resolve_workspace_dir

                    # sanitise: basename only, no path traversal.
                    safe_name = _os.path.basename(filename)
                    if not safe_name or safe_name in (".", ".."):
                        self._send_json(400, {"ok": False, "error": "非法文件名"}); return
                    length = int(self.headers.get("Content-Length", 0) or 0)
                    if length <= 0:
                        self._send_json(400, {"ok": False, "error": "空文件"}); return
                    if length > 64 * 1024 * 1024:  # 64 MB cap
                        self._send_json(400, {"ok": False, "error": "文件过大（上限 64MB）"}); return
                    data = self.rfile.read(length)
                    ws = _resolve_workspace_dir(project or None)
                    inputs_dir = _os.path.join(ws, "inputs")
                    _os.makedirs(inputs_dir, exist_ok=True)
                    dest = _os.path.join(inputs_dir, safe_name)
                    with open(dest, "wb") as fh:
                        fh.write(data)
                    self._send_json(200, {"ok": True, "filename": safe_name, "size": len(data)})
                except Exception as e:
                    self._send_json(200, {"ok": False, "error": str(e)})
            else:
                self._send_json(404, {"error": "not found"})

        def do_GET(self):
            p = urlparse(self.path).path
            q = parse_qs(urlparse(self.path).query)

            if p in ("/", "/index.html"):
                body = _PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            elif p == "/api/monitor/stream":
                ms = _MonitorStream(); ms.start(); self._sse(ms)

            elif p == "/api/discuss/stream":
                topic = (q.get("topic", [""])[0]).strip()
                if not topic: self._send_json(400, {"error":"topic required"}); return
                ds = _DiscussStream(topic, int(q.get("rounds",["2"])[0])); ds.start(); self._sse(ds)

            elif p == "/api/vibe/stream":
                task = (q.get("task", [""])[0]).strip()
                if not task: self._send_json(400, {"error":"task required"}); return
                vs = _VibeStream(task); vs.start(); self._sse(vs)

            elif p == "/api/auto/stream":
                task = (q.get("task", [""])[0]).strip()
                project = (q.get("project", [""])[0]).strip()
                ex_model = (q.get("executor_model", [""])[0]).strip()
                sup_model = (q.get("supervisor_model", [""])[0]).strip()
                directive = (q.get("directive", [""])[0]).strip()
                cq = (q.get("central_question", [""])[0]).strip()
                pc = (q.get("primary_claim", [""])[0]).strip()
                fld = (q.get("field", [""])[0]).strip()
                if not task: self._send_json(400, {"error":"task required"}); return
                aas = _AutoStream(task, project, ex_model, sup_model, directive, cq, pc, fld); aas.start(); self._sse(aas)

            elif p == "/api/auto/active":
                # Whether a project is currently running in the background — lets
                # the UI warn before a double-start / after a browser reconnect.
                project = (q.get("project", [""])[0]).strip()
                self._send_json(200, {"active": _AutoStream.is_active(project or "project")})

            elif p == "/api/report":
                # Markdown progress report for a project, projected from its
                # durable event stream (what AiViber did on your behalf).
                project = (q.get("project", [""])[0]).strip()
                try:
                    import os as _os

                    from dual_ai_orchestrator.app.autonomous import (
                        _resolve_workspace_dir, project_db_path, project_id_for,
                    )
                    from dual_ai_orchestrator.app.project_report import build_markdown_report
                    from dual_ai_orchestrator.persistence.database import init_db
                    from dual_ai_orchestrator.persistence.event_store import EventStore

                    ws = _resolve_workspace_dir(project or None)
                    db = project_db_path(ws)
                    pid = project_id_for(ws)
                    if not _os.path.isfile(db):
                        self._send_json(200, {"ok": True, "markdown":
                            f"# 项目进展报告 — {pid}\n\n_这个项目还没有持久化记录（尚未运行过）。_\n"})
                        return
                    conn = init_db(db)
                    try:
                        events = EventStore(conn).query(project_id=pid)
                        md = build_markdown_report(pid, events)
                    finally:
                        conn.close()
                    self._send_json(200, {"ok": True, "project_id": pid, "markdown": md})
                except Exception as e:
                    self._send_json(200, {"ok": False, "error": str(e)})

            elif p == "/api/paper":
                # Assemble the workspace's Markdown sections into one paper draft.
                project = (q.get("project", [""])[0]).strip()
                download = q.get("download", [""])[0] == "1"
                try:
                    from dual_ai_orchestrator.app.autonomous import (
                        _resolve_workspace_dir, project_id_for,
                    )
                    from dual_ai_orchestrator.app.paper_export import export_paper

                    ws = _resolve_workspace_dir(project or None)
                    pid = project_id_for(ws)
                    md = export_paper(pid, ws)
                    if download:
                        body = md.encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/markdown; charset=utf-8")
                        self.send_header("Content-Disposition",
                                         f'attachment; filename="{pid}_paper_draft.md"')
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    else:
                        self._send_json(200, {"ok": True, "project_id": pid, "markdown": md})
                except Exception as e:
                    self._send_json(200, {"ok": False, "error": str(e)})

            elif p == "/api/projects":
                # List persisted projects under the workspace base + plan progress.
                try:
                    from dual_ai_orchestrator.app.autonomous import default_workspace_base
                    from dual_ai_orchestrator.app.project_registry import list_projects
                    self._send_json(200, {"ok": True, "projects": list_projects(default_workspace_base())})
                except Exception as e:
                    self._send_json(200, {"ok": False, "projects": [], "error": str(e)})

            elif p == "/api/models":
                try:
                    from dual_ai_orchestrator.providers.kiro_api import (
                        kiro_api_available, load_kiro_api_config, list_models,
                    )
                    if not kiro_api_available():
                        self._send_json(200, {"available": False, "models": []}); return
                    cfg = load_kiro_api_config()
                    models = list_models(cfg)
                    self._send_json(200, {
                        "available": True,
                        "models": models,
                        "defaults": {"executor": cfg.executor_model, "supervisor": cfg.supervisor_model},
                    })
                except Exception as e:
                    self._send_json(200, {"available": False, "models": [], "error": str(e)})

            else:
                self._send_json(404, {"error":"not found"})

    return Handler


# ═══════════════════════════════════════════════════════════════════════════
# Entry points
# ═══════════════════════════════════════════════════════════════════════════

def serve(*, host="127.0.0.1", port=8732) -> None:
    httpd = ThreadingHTTPServer((host, port), _make_handler())
    url = f"http://{host}:{port}"
    print(f"AiViber started -> {url}  (localhost only, Ctrl+C to stop)")
    import webbrowser
    webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="AiViber — unified control tower")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8732)
    args = p.parse_args()
    serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
