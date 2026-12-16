"""Vibe Coding web panel — Executor works with real tools, Supervisor reviews.

SSE-driven, standard-library only.  The human describes a task; the Executor
agent reads / writes files and runs commands to complete it while the Supervisor
(a different model) reviews the result.  Every tool call, result, and review is
rendered live in the browser.
"""

from __future__ import annotations

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from dual_ai_orchestrator.app.vibe import VibeSession, build_default_vibe_adapters

__all__ = ["serve", "main"]

# ═══════════════════════════════════════════════════════════════════════════
# Session wrapper (bridges blocking VibeSession → SSE queue)
# ═══════════════════════════════════════════════════════════════════════════


class _StreamingVibeSession:
    def __init__(self, task: str) -> None:
        self.task = task
        self._queue: queue.Queue[dict | None] = queue.Queue()

    def start(self) -> None:
        t = threading.Thread(target=self._run, daemon=True)
        t.start()

    def _run(self) -> None:
        try:
            executor, supervisor = build_default_vibe_adapters(timeout=180.0)
            vib = VibeSession(self.task, executor, supervisor)
            vib.run(on_event=lambda ev: self._queue.put(ev))
        except Exception as exc:
            self._queue.put({"type": "error", "message": str(exc)})
        finally:
            self._queue.put(None)

    def events(self):
        while True:
            ev = self._queue.get()
            if ev is None:
                break
            yield ev


def _stream_sse(wfile, session: _StreamingVibeSession) -> None:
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
<title>Vibe Coding · AI 执行面板</title>
<style>
:root{--bg:#0b0e14;--surface:#131720;--card:#191e2a;--border:#242b38;--mut:#7c859a;
 --accent:#6ea8fe;--green:#3fb950;--orange:#f0883e;--red:#f85149;--purple:#a78bfa;
 --radius:10px;--font:system-ui,"Microsoft YaHei",sans-serif}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:var(--font);background:var(--bg);color:#d1d5db;line-height:1.6}
#topbar{position:sticky;top:0;z-index:10;background:var(--surface);border-bottom:1px solid var(--border);
 padding:12px 18px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
#topbar h1{font-size:16px;color:#e6e9ef;white-space:nowrap}
#topbar input{flex:1;min-width:220px;font:inherit;font-size:13px;padding:7px 10px;border-radius:7px;
 border:1px solid var(--border);background:var(--bg);color:#d1d5db;outline:none}
#topbar input:focus{border-color:var(--accent)}
#topbar button{font:inherit;font-size:13px;padding:7px 14px;border-radius:7px;border:none;cursor:pointer;font-weight:600}
#topbar button:disabled{opacity:.4;cursor:not-allowed}
.btn-go{background:var(--accent);color:#0b0e14}
.btn-stop{background:var(--red);color:#fff;display:none}
#status-bar{padding:6px 18px;font-size:12px;color:var(--accent);min-height:26px;display:flex;align-items:center;gap:8px}
.dot{width:7px;height:7px;border-radius:50%;background:var(--accent);animation:pulse 1.2s infinite}
@keyframes pulse{0%,100%{opacity:.25}50%{opacity:1}}
main{max-width:960px;margin:0 auto;padding:16px 18px 100px}
.card{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);
 padding:12px 16px;margin:10px 0;animation:slide .25s ease}
@keyframes slide{from{opacity:0;transform:translateY(6px)}to{opacity:1}}
.card .label{font-size:11px;font-weight:700;text-transform:uppercase;margin-bottom:6px;display:flex;align-items:center;gap:6px}
.card .label .icon{width:18px;height:18px;border-radius:4px;display:flex;align-items:center;justify-content:center;font-size:10px;color:#0b0e14}
.tool-call{border-left:3px solid var(--orange)}
.tool-call .icon{background:var(--orange)}
.tool-result{border-left:3px solid var(--mut)}
.tool-result .icon{background:var(--mut)}
.review-card{border-left:3px solid var(--purple)}
.review-card .icon{background:var(--purple)}
.done-card{border:2px solid var(--green)}
.card .body{white-space:pre-wrap;font-size:13.5px;line-height:1.65;word-break:break-word}
.card .body code{background:#1e2433;padding:1px 5px;border-radius:4px;font-size:12.5px}
.card tool-args{display:block;margin-top:6px;padding:8px 10px;background:#1a1f2b;border-radius:6px;
 font-family:"Cascadia Code","Fira Code",monospace;font-size:12px;white-space:pre-wrap;overflow-x:auto}
.round-badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:700;
 background:var(--accent);color:#0b0e14;margin-right:6px}
#empty-hint{text-align:center;color:var(--mut);padding:50px 0;font-size:14px}
#empty-hint p{margin:6px 0}
</style></head>
<body>
<div id="topbar">
 <h1>Vibe Coding · AI 执行面板</h1>
 <input id="task" placeholder="描述任务，例如: 在 src/ 下创建一个数据分析脚本…" autofocus>
 <button class="btn-go" id="startBtn" onclick="start()">▶ 执行</button>
 <button class="btn-stop" id="stopBtn" onclick="stop()">⏹ 停止</button>
</div>
<div id="status-bar"></div>
<main id="feed">
 <div id="empty-hint">
  <p>👆 输入你要完成的任务</p>
  <p style="font-size:12px">执行者会读取文件、写代码、运行命令 — 审查者会评估结果</p>
 </div>
</main>
<script>
let evtSource=null, running=false, currentRoundEl=null, roundIndex=0;
const $=id=>document.getElementById(id);

function start(){
 const task=$('task').value.trim(); if(!task){alert('请先描述任务');return;}
 $('startBtn').disabled=true;$('stopBtn').style.display='';$('feed').innerHTML='';
 $('empty-hint')&&$('empty-hint').remove();running=true;roundIndex=0;currentRoundEl=null;

 const url='/api/stream?task='+encodeURIComponent(task);
 evtSource=new EventSource(url);
 evtSource.onmessage=function(e){try{handle(JSON.parse(e.data))}catch(_){}};
 evtSource.onerror=function(){if(running){$('status-bar').innerHTML='<span style="color:var(--red)">连接中断</span>';stop();}};
}

function stop(){
 if(evtSource){evtSource.close();evtSource=null;}
 $('status-bar').innerHTML='已停止。';
 $('stopBtn').style.display='none';$('startBtn').disabled=false;running=false;
}

function addCard(className,label,icon,body){
 const d=document.createElement('div');d.className='card '+className;
 d.innerHTML='<div class="label"><span class="icon">'+icon+'</span>'+label+'</div><div class="body">'+body+'</div>';
 $('feed').appendChild(d);d.scrollIntoView({behavior:'smooth',block:'end'});
 return d;
}

function handle(ev){
 switch(ev.type){
 case 'status':
  if(ev.round&&ev.round!==roundIndex){
   roundIndex=ev.round;
   const sep=document.createElement('div');
   sep.innerHTML='<span class="round-badge">第 '+ev.round+' 轮</span>';
   sep.style.cssText='margin:14px 0 6px;text-align:center';
   $('feed').appendChild(sep);
  }
  $('status-bar').innerHTML='<span class="dot"></span>'+ev.message;
  break;

 case 'tool_call':
  addCard('tool-call','调用工具: '+ev.name,'🔧',
   '<tool-args>'+JSON.stringify(ev.args||{},null,2)+'</tool-args>');
  break;

 case 'tool_result':
  addCard('tool-result','结果: '+ev.name,'📋',(ev.result||'(空)').slice(0,3000));
  break;

 case 'executor_done':
  addCard('','执行者总结','✅',(ev.summary||'').slice(0,4000));
  break;

 case 'review':
  const isApproved=ev.content&&ev.content.toUpperCase().startsWith('APPROVED');
  addCard('review-card','审查者评估','🔍',ev.content||'');
  $('status-bar').innerHTML=isApproved
   ?'<span style="color:var(--green)">审查通过 ✓</span>'
   :'<span style="color:var(--orange)">需要修改，进入下一轮…</span>';
  break;

 case 'done':
  $('status-bar').innerHTML=ev.ok
   ?'<span style="color:var(--green)">'+ev.message+'</span>'
   :'<span style="color:var(--orange)">'+ev.message+'</span>';
  $('stopBtn').style.display='none';$('startBtn').disabled=false;running=false;
  if(evtSource){evtSource.close();evtSource=null;}
  break;

 case 'error':
  $('status-bar').innerHTML='<span style="color:var(--red)">'+ev.message+'</span>';
  stop();break;
 }
}
</script></body></html>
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
                session = _StreamingVibeSession(task)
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


# ═══════════════════════════════════════════════════════════════════════════
# Entry points
# ═══════════════════════════════════════════════════════════════════════════

def serve(*, host="127.0.0.1", port=8733) -> None:
    httpd = ThreadingHTTPServer((host, port), _make_handler())
    url = f"http://{host}:{port}"
    print(f"Vibe Coding 面板已启动 -> {url}  (仅本机, Ctrl+C 退出)")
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

    p = argparse.ArgumentParser(description="Vibe Coding - AI 执行面板")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8733)
    args = p.parse_args()
    serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
