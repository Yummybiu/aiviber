"""Live Monitor — real-time visualisation of the Claude Code ⟷ DeepSeek conversation.

Watches ``_work_log.jsonl`` (written by :mod:`work_log`) and pushes every new
event to the browser via SSE.  No polling on the client; the server watches the
file and streams.

Port 8735 — separate from discussion (8732), vibe (8733), autonomous (8734).
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from dual_ai_orchestrator.app.work_log import LOG_PATH, read_events

__all__ = ["serve", "main"]

# ═══════════════════════════════════════════════════════════════════════════
# File-tailer: watches _work_log.jsonl and pushes new lines into a queue
# ═══════════════════════════════════════════════════════════════════════════


class _LogTailer:
    def __init__(self) -> None:
        self._queue: queue.Queue[dict | None] = queue.Queue()
        self._stop = threading.Event()
        self._pos = 0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        # Send all existing events first
        for ev in read_events():
            self._queue.put(ev)
        self._pos = len(read_events())
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def events(self):
        while True:
            ev = self._queue.get()
            if ev is None:
                break
            yield ev

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                current = read_events()
                new_events = current[self._pos:]
                for ev in new_events:
                    self._queue.put(ev)
                self._pos = len(current)
            except Exception:
                pass
            self._stop.wait(0.5)


def _stream_sse(wfile, tailer: _LogTailer) -> None:
    try:
        for ev in tailer.events():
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
<title>AiViber · 实时监视</title>
<style>
:root{--bg:#0b0e14;--surface:#131720;--card:#191e2a;--border:#242b38;
 --mut:#7c859a;--accent:#6ea8fe;--green:#3fb950;--orange:#f0883e;--red:#f85149;--purple:#a78bfa;
 --radius:10px;--font:system-ui,"Microsoft YaHei",sans-serif}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:var(--font);background:var(--bg);color:#d1d5db;line-height:1.6}
#topbar{position:sticky;top:0;z-index:10;background:var(--surface);border-bottom:1px solid var(--border);
 padding:10px 18px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
#topbar h1{font-size:15px;color:#e6e9ef}
.badge-live{background:var(--green);color:#0b0e14;padding:3px 10px;border-radius:10px;font-size:11px;font-weight:700}
.badge-wait{background:var(--mut);color:#0b0e14;padding:3px 10px;border-radius:10px;font-size:11px;font-weight:700}
#stats{padding:6px 18px;font-size:11px;color:var(--mut);display:flex;gap:16px;flex-wrap:wrap}
main{max-width:960px;margin:0 auto;padding:16px 18px 100px}
.event{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);
 padding:12px 16px;margin:8px 0;animation:slide .25s ease;max-width:94%}
.event.claude{border-left:3px solid var(--accent)}
.event.deepseek{border-left:3px solid var(--purple)}
.event.system{border-left:2px solid var(--mut);opacity:.8}
.event.decision-approved{border-left:4px solid var(--green);background:#0f1a15}
.event.decision-revision{border-left:4px solid var(--orange);background:#1a1510}
.event.escalation{border:2px solid var(--red);background:#1a1015}
@keyframes slide{from{opacity:0;transform:translateY(6px)}to{opacity:1}}
.event .head{display:flex;align-items:center;gap:8px;margin-bottom:6px;font-size:11px}
.event .actor{font-weight:700;font-size:12px}
.event.claude .actor{color:var(--accent)}
.event.deepseek .actor{color:var(--purple)}
.event .ts{color:var(--mut);margin-left:auto;font-size:10px}
.event .body{white-space:pre-wrap;font-size:13.5px;line-height:1.65;word-break:break-word}
.big-decision{padding:12px 16px;border-radius:var(--radius);font-size:15px;font-weight:700;
 text-align:center;margin:12px 0;animation:slide .3s ease}
#empty{text-align:center;color:var(--mut);padding:60px 20px}
#empty .pulse{display:inline-block;width:40px;height:40px;border-radius:50%;border:3px solid var(--accent);
 animation:spin 2s linear infinite;border-top-color:transparent;margin-bottom:16px}
@keyframes spin{to{transform:rotate(360deg)}}
#guide{text-align:center;color:var(--mut);padding:8px 0;font-size:12px;border-bottom:1px solid var(--border)}
</style></head>
<body>
<div id="topbar">
 <h1>AiViber · 实时监视</h1>
 <span id="connBadge" class="badge-wait">等待连接…</span>
 <span style="font-size:11px;color:var(--mut)">Claude Code (执行) ⟷ DeepSeek (审查)</span>
</div>
<div id="guide">💡 用法：<b>先双击启动监视.bat</b> → 然后在 Claude Code 对话中给 cc 发任务。每一步都会实时出现在下方。</div>
<div id="stats">
 <span id="statCount">事件: 0</span>
 <span id="statUpdate">最后更新: --</span>
 <span id="statHeart" style="color:var(--green);display:none">● SSE 连接正常</span>
</div>
<main id="feed">
 <div id="empty">
  <div class="pulse"></div>
  <p style="font-size:15px">等待 cc 开始执行任务…</p>
  <p style="font-size:12px;margin-top:6px">在 Claude Code 对话中说 "cc, 做 XXX"，每一步都会实时出现在这里。</p>
  <p style="font-size:12px">Claude Code 的操作用<span style="color:var(--accent)">蓝色</span>显示，DeepSeek 的审查用<span style="color:var(--purple)">紫色</span>显示。</p>
 </div>
</main>
<script>
let evtSource=null,userScrolled=false,lastScroll=0,eventCount=0;

window.addEventListener('scroll',function(){
 const near=(window.innerHeight+window.scrollY)>=document.body.scrollHeight-120;
 if(!near){userScrolled=true;lastScroll=Date.now()}else userScrolled=false;
},{passive:true});

function scrollIfNeeded(){
 if(userScrolled&&Date.now()-lastScroll<800)return;
 if(userScrolled)return;
 window.scrollTo({top:document.body.scrollHeight,behavior:'auto'});
}

function now(){return new Date().toLocaleTimeString('zh-CN',{hour12:false})}

function connect(){
 evtSource=new EventSource('/api/stream');
 evtSource.onopen=function(){
  document.getElementById('connBadge').textContent='● 已连接';
  document.getElementById('connBadge').className='badge-live';
  document.getElementById('statHeart').style.display='';
 };
 evtSource.onmessage=function(e){
  try{
   const ev=JSON.parse(e.data);
   eventCount++;
   document.getElementById('statCount').textContent='事件: '+eventCount;
   document.getElementById('statUpdate').textContent='最后更新: '+now();
   render(ev);
   scrollIfNeeded();
  }catch(_){}
 };
 evtSource.onerror=function(){
  document.getElementById('connBadge').textContent='重新连接中…';
  document.getElementById('connBadge').className='badge-wait';
  document.getElementById('statHeart').style.display='none';
  setTimeout(connect,2000);
 };
}

function render(ev){
 const feed=document.getElementById('feed');
 const empty=document.getElementById('empty');
 if(empty)empty.remove();

 // decision banner
 if(ev.type==='supervisor_decision'){
  const isOk=ev.content&&ev.content.toUpperCase().includes('APPROVED');
  const banner=document.createElement('div');
  banner.className='big-decision';
  banner.style.background=isOk?'#0f1a15':'#1a1510';
  banner.style.color=isOk?'var(--green)':'var(--orange)';
  const label=isOk?'✅ 审查通过':'⚠️ 需要修改';
  banner.textContent=label+' — '+ev.content;
  feed.appendChild(banner);
  return;
 }

 // session markers
 if(ev.type==='session_start'){
  const banner=document.createElement('div');
  banner.className='big-decision';
  banner.style.background='#101a24';banner.style.color='var(--accent)';
  banner.textContent='▶ 任务开始: '+ev.content;
  feed.appendChild(banner);return;
 }
 if(ev.type==='session_end'){
  const banner=document.createElement('div');
  banner.className='big-decision';
  banner.style.background='#0f1a15';banner.style.color='var(--green)';
  banner.textContent='✓ 任务完成: '+ev.content;
  feed.appendChild(banner);return;
 }

 // round markers
 if(ev.type==='round_complete'){
  const tag=document.createElement('div');
  tag.style.cssText='text-align:center;color:var(--mut);font-size:11px;padding:4px 0';
  tag.textContent='—— '+ev.content+' ——';
  feed.appendChild(tag);return;
 }

 // normal event card
 const d=document.createElement('div');
 let cls='event ';
 if(ev.actor==='claude')cls+='claude';
 else if(ev.actor==='deepseek')cls+='deepseek';
 else cls+='system';
 if(ev.type==='supervisor_review')cls+=' deepseek';
 if(ev.meta&&ev.meta.decision==='APPROVED')cls+=' decision-approved';
 if(ev.meta&&ev.meta.decision==='REVISION_NEEDED')cls+=' decision-revision';
 if(ev.type==='escalation')cls='event escalation';
 d.className=cls;

 const labels={claude:'Claude Code (执行者)',deepseek:'DeepSeek (审查者)',human:'人类',system:'系统'};
 const icons={claude:'🔵',deepseek:'🟣',human:'👤',system:'⚙'};
 const actor=ev.actor||'system';

 d.innerHTML='<div class="head"><span>'+icons[actor]+'</span><span class="actor">'+labels[actor]+'</span><span class="ts">'+ev.ts+'</span></div>'
  +'<div class="body">'+escapeHtml(ev.content||'')+'</div>';
 feed.appendChild(d);
}

function escapeHtml(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}

connect();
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
                tailer = _LogTailer()
                tailer.start()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Connection", "keep-alive")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                _stream_sse(self.wfile, tailer)
            else:
                self._send_json(404, {"error": "not found"})

    return Handler


def serve(*, host="127.0.0.1", port=8735) -> None:
    httpd = ThreadingHTTPServer((host, port), _make_handler())
    url = f"http://{host}:{port}"
    print(f"Live Monitor started -> {url}")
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
    p = argparse.ArgumentParser(description="Live Monitor — Claude Code <-> DeepSeek")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8735)
    args = p.parse_args()
    serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
