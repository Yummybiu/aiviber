"""Autonomous Workbench dashboard — governed Executor + Supervisor loop.

SSE-driven panel that shows the full autonomous work loop live:
 * Executor tool calls / results (with Permission Gate verdicts)
 * Supervisor review decisions
 * Escalation points (human clicks to continue / abort)
 * Budget / gate status

Port 8734 — separate from discussion (8732) and vibe (8733).
"""

from __future__ import annotations

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from dual_ai_orchestrator.app.autonomous import AutonomousSession

__all__ = ["serve", "main"]

# ═══════════════════════════════════════════════════════════════════════════
# SSE bridge
# ═══════════════════════════════════════════════════════════════════════════


class _StreamingSession:
    def __init__(self, task: str) -> None:
        self.task = task
        self._session: AutonomousSession | None = None
        self._queue: queue.Queue[dict | None] = queue.Queue()

    def start(self) -> None:
        t = threading.Thread(target=self._run, daemon=True)
        t.start()

    def _run(self) -> None:
        try:
            self._session = AutonomousSession(self.task, db_path=":memory:", max_rounds=3, budget_limit=5.0)
            self._session._queue = self._queue  # redirect events to our queue
            self._session._run()
        except Exception as exc:
            self._queue.put({"type": "error", "message": str(exc)})
        finally:
            self._queue.put(None)

    def stop(self) -> None:
        if self._session:
            self._session.stop()

    def events(self):
        while True:
            ev = self._queue.get()
            if ev is None:
                break
            yield ev


def _stream_sse(wfile, session: _StreamingSession) -> None:
    try:
        for ev in session.events():
            data = json.dumps(ev, ensure_ascii=False)
            wfile.write(f"data: {data}\n\n".encode("utf-8"))
            wfile.flush()
    except (BrokenPipeError, ConnectionResetError, OSError):
        pass


# ═══════════════════════════════════════════════════════════════════════════
# Embedded single-page UI
# ═══════════════════════════════════════════════════════════════════════════

_PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Autonomous Workbench · 自治工作台</title>
<style>
:root{--bg:#0b0e14;--surface:#131720;--card:#191e2a;--border:#242b38;
 --mut:#7c859a;--accent:#6ea8fe;--green:#3fb950;--orange:#f0883e;--red:#f85149;--purple:#a78bfa;
 --radius:10px;--font:system-ui,"Microsoft YaHei",sans-serif}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:var(--font);background:var(--bg);color:#d1d5db;line-height:1.6}
#topbar{position:sticky;top:0;z-index:10;background:var(--surface);border-bottom:1px solid var(--border);
 padding:12px 18px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
#topbar h1{font-size:16px;color:#e6e9ef}
#topbar input{flex:1;min-width:220px;font:inherit;font-size:13px;padding:7px 10px;border-radius:7px;
 border:1px solid var(--border);background:var(--bg);color:#d1d5db;outline:none}
#topbar input:focus{border-color:var(--accent)}
#topbar button{font:inherit;font-size:13px;padding:7px 14px;border-radius:7px;border:none;cursor:pointer;font-weight:600}
#topbar button:disabled{opacity:.4}
.btn-go{background:var(--accent);color:#0b0e14}
.btn-stop{background:var(--red);color:#fff;display:none}
#status-bar{padding:6px 18px;font-size:12px;min-height:26px;display:flex;align-items:center;gap:8px;color:var(--accent)}
.dot{width:7px;height:7px;border-radius:50%;background:var(--accent);animation:pulse 1.2s infinite}
@keyframes pulse{0%,100%{opacity:.25}50%{opacity:1}}
main{max-width:960px;margin:0 auto;padding:16px 18px 100px}
.card{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);
 padding:12px 16px;margin:10px 0;animation:slide .25s ease;max-width:92%}
@keyframes slide{from{opacity:0;transform:translateY(6px)}to{opacity:1}}
.card.tool-call{border-left:3px solid var(--orange)}
.card.tool-result{border-left:3px solid var(--mut)}
.card.gate-blocked{border-left:3px solid var(--red)}
.card.review{border-left:3px solid var(--purple)}
.card.escalation{border:2px solid var(--red);background:#1a1015}
.card .head{font-size:11px;font-weight:700;margin-bottom:6px;display:flex;align-items:center;gap:6px;text-transform:uppercase}
.card .head .badge{padding:2px 8px;border-radius:10px;font-size:10px;color:#0b0e14}
.badge-tool{background:var(--orange)} .badge-result{background:var(--mut)} .badge-block{background:var(--red)}
.badge-review{background:var(--purple)} .badge-escalation{background:var(--red);color:#fff}
.card .body{white-space:pre-wrap;font-size:13.5px;line-height:1.65;word-break:break-word}
.card pre{background:#1a1f2b;padding:8px 10px;border-radius:6px;font-family:monospace;font-size:12px;overflow-x:auto;margin-top:6px}
.round-tag{display:inline-block;padding:3px 10px;border-radius:10px;font-size:11px;font-weight:700;
 background:var(--accent);color:#0b0e14;margin:12px 0 4px}
.escalation-actions{display:flex;gap:8px;margin-top:10px}
.escalation-actions button{font:inherit;font-size:12px;padding:6px 14px;border-radius:6px;border:none;cursor:pointer;font-weight:600}
.btn-resume{background:var(--green);color:#0b0e14}
.btn-abort{background:var(--red);color:#fff}
#stats{display:flex;gap:16px;padding:8px 18px;font-size:11px;color:var(--mut);flex-wrap:wrap}
#stats span{background:var(--card);padding:4px 10px;border-radius:6px;border:1px solid var(--border)}
#empty-hint{text-align:center;color:var(--mut);padding:50px 0}
</style></head>
<body>
<div id="topbar">
 <h1>Autonomous Workbench</h1>
 <input id="task" placeholder="描述任务… 例如: 重构 src/ 下的工具模块,增加单元测试" autofocus>
 <button class="btn-go" id="startBtn" onclick="start()">▶ 执行</button>
 <button class="btn-stop" id="stopBtn" onclick="stop()">⏹ 停止</button>
</div>
<div id="status-bar"></div>
<div id="stats">
 <span>🔒 Permission Gate: 活跃</span>
 <span>💰 Budget Sentinel: 活跃</span>
 <span>📝 Event Store: 记录中</span>
 <span>👁 Supervisor: DeepSeek</span>
</div>
<main id="feed">
 <div id="empty-hint">
  <p style="font-size:15px">👆 输入任务 — AI 执行者干事，AI 审查者把关</p>
  <p style="font-size:12px;margin-top:6px">Permission Gate · Budget Sentinel · Event Store 全程在岗</p>
 </div>
</main>
<script>
let evtSource=null,running=false,toolCount=0;
const $=id=>document.getElementById(id);

function start(){
 const task=$('task').value.trim();if(!task){alert('请先描述任务');return;}
 $('startBtn').disabled=true;$('stopBtn').style.display='';$('feed').innerHTML='';
 $('empty-hint')&&$('empty-hint').remove();running=true;toolCount=0;

 const url='/api/stream?task='+encodeURIComponent(task);
 evtSource=new EventSource(url);
 evtSource.onmessage=function(e){try{handle(JSON.parse(e.data))}catch(_){}};
 evtSource.onerror=function(){if(running){stop();}};
}

function stop(){
 if(evtSource){evtSource.close();evtSource=null;}
 $('status-bar').innerHTML='已停止。';
 $('stopBtn').style.display='none';$('startBtn').disabled=false;running=false;
}

function card(cls,head,badge,body){const d=document.createElement('div');
 d.className='card '+cls;
 d.innerHTML='<div class="head"><span class="badge '+badge+'">'+head+'</span></div><div class="body">'+body+'</div>';
 $('feed').appendChild(d);d.scrollIntoView({behavior:'smooth',block:'end'});return d;}

function handle(ev){
 switch(ev.type){
 case 'status':
  $('status-bar').innerHTML='<span class="dot"></span>'+ev.message;
  if(ev.budget_limit) $('stats').innerHTML+='<span>💵 预算上限: $'+ev.budget_limit+'</span>';
  break;
 case 'round_start':
  const tag=document.createElement('div');tag.className='round-tag';
  tag.textContent='第 '+ev.round+' 轮 · '+(ev.phase==='executor'?'执行者干事':'审查者评估');
  $('feed').appendChild(tag);
  break;
 case 'round_phase':
  $('status-bar').innerHTML='<span class="dot"></span>'+ev.message;
  break;
 case 'tool_call':
  toolCount++;
  card('tool-call','🔧 '+ev.name,'badge-tool',
   '参数:<pre>'+JSON.stringify(ev.args||{},null,2).slice(0,1000)+'</pre>');
  $('stats').innerHTML=$('stats').innerHTML.replace(/工具调用: \d+/,'工具调用: '+toolCount);
  break;
 case 'tool_result':
  card('tool-result','📋 结果: '+ev.name,'badge-result',(ev.result||'(空)').slice(0,2500));
  break;
 case 'gate_blocked':
  card('gate-blocked','🚫 权限门拦截: '+ev.tool+' ('+ev.level+')','badge-block',
   '原因: '+ev.reason+'\n该操作已升级为人工决策点。');
  break;
 case 'executor_done':
  card('','✅ 执行者总结 (本轮调用了 '+ev.tools_used+' 个工具)','badge-result',
   (ev.summary||'').slice(0,4000));
  break;
 case 'review':
  const isOk=ev.content&&ev.content.toUpperCase().startsWith('APPROVED');
  card('review','🔍 审查者: '+(isOk?'通过 ✓':'需修改'),'badge-review',ev.content||'');
  $('status-bar').innerHTML=isOk
   ?'<span style="color:var(--green)">审查通过 ✓</span>'
   :'<span style="color:var(--orange)">需修改，进入下一轮…</span>';
  break;
 case 'escalation':
  const c=card('escalation','⚠️ 人工决策点: '+ev.reason+' (权限级别: '+ev.level+')','badge-escalation',
   '已完成 '+ev.completed_rounds+' 轮，调用 '+ev.tools_called+' 次工具\n不可逆操作: '+(ev.irreversible?'是 ⚠️':'否'));
  const acts=document.createElement('div');acts.className='escalation-actions';
  acts.innerHTML='<button class="btn-resume" onclick="stop()">继续执行</button><button class="btn-abort" onclick="stop()">终止任务</button>';
  c.appendChild(acts);break;
 case 'done':
  $('status-bar').innerHTML=ev.ok
   ?'<span style="color:var(--green)">'+ev.message+'</span>'
   :'<span style="color:var(--orange)">'+ev.message+'</span>';
  $('stopBtn').style.display='none';$('startBtn').disabled=false;running=false;
  if(ev.tools_called) $('stats').innerHTML=$('stats').innerHTML.replace(/工具调用: \d+/,'工具调用: '+ev.tools_called);
  if(evtSource){evtSource.close();evtSource=null;}break;
 case 'error':$('status-bar').innerHTML='<span style="color:var(--red)">'+ev.message+'</span>';stop();break;
 }
}
</script>
</body></html>
"""


# ═══════════════════════════════════════════════════════════════════════════
# HTTP handler
# ═══════════════════════════════════════════════════════════════════════════

def _make_handler():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a) -> None: pass
        def _send_json(self, code, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = _PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/stream":
                parsed = urlparse(self.path)
                params = parse_qs(parsed.query)
                task = (params.get("task", [""])[0]).strip()
                if not task:
                    self._send_json(400, {"ok": False, "error": "task required"})
                    return
                session = _StreamingSession(task)
                session.start()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Connection", "keep-alive")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                _stream_sse(self.wfile, session)
            else:
                self._send_json(404, {"error": "not found"})

    return Handler


def serve(*, host="127.0.0.1", port=8734) -> None:
    httpd = ThreadingHTTPServer((host, port), _make_handler())
    url = f"http://{host}:{port}"
    print(f"Autonomous Workbench 已启动 -> {url}  (仅本机, Ctrl+C 退出)")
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
    p = argparse.ArgumentParser(description="Autonomous Workbench")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8734)
    args = p.parse_args()
    serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
