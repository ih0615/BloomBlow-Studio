"""Minimal local browser 6-point hair anchor picker (high/mid/low x L/R + head tilt angle)."""

import argparse
import http.server
import json
import os
import sys
import urllib.parse
import webbrowser

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
import generate_motion_frames as gmf

HTML_PAGE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>BloomBlow 6-Point Anchor Picker</title>
<style>
  *{box-sizing:border-box} body{margin:0;font-family:system-ui,sans-serif;background:#11141b;color:#e5e7eb;display:flex;height:100vh;overflow:hidden}
  #left{width:230px;border-right:1px solid #262c3a;display:flex;flex-direction:column}
  #left header{padding:10px;border-bottom:1px solid #262c3a;font-size:12px}
  #frames{flex:1;overflow:auto;padding:4px}
  .fi{display:flex;justify-content:space-between;padding:5px 8px;border-radius:5px;cursor:pointer;font-size:12px}
  .fi:hover{background:#1d2230} .fi.act{background:#2563eb;color:#fff} .fi .ed{color:#4ade80;font-weight:700}
  #center{flex:1;display:flex;flex-direction:column;position:relative;background:#171b24}
  #bar{padding:8px 12px;border-bottom:1px solid #262c3a;display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:12px}
  button{background:#252c3d;color:#e5e7eb;border:1px solid #374151;border-radius:5px;padding:5px 10px;cursor:pointer;font-size:12px}
  button:hover{background:#334155} button.pri{background:#16a34a;border-color:#15803d;color:#fff;font-weight:600}
  #wrap{flex:1;overflow:hidden;position:relative;cursor:crosshair} canvas{display:block}
  #right{width:270px;border-left:1px solid #262c3a;padding:12px;font-size:12px;overflow:auto}
  .pt-row{display:flex;align-items:center;justify-content:space-between;padding:4px 6px;border-radius:4px;margin-bottom:3px;background:#1b202c}
  .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
  .muted{color:#9ca3af;font-size:11px;line-height:1.45}
  code{background:#1f2937;padding:1px 4px;border-radius:3px;font-size:11px}
</style></head><body>
<div id="left">
  <header>
    <div><b id="stName">style</b> · 6-Point Anchors</div>
    <div style="margin-top:6px"><label><input type="checkbox" id="fltAction"> 기울기/눕기/피격만 보기</label></div>
  </header>
  <div id="frames"></div>
</div>
<div id="center">
  <div id="bar">
    <button id="prevBtn">◀ 이전 (A)</button>
    <button id="nextBtn">다음 (D) ▶</button>
    <label>확대 <input type="range" id="zoom" min="0.5" max="4" step="0.1" value="1.5" style="width:90px"></label>
    <label>머리각(ang) <input type="range" id="ang" min="-180" max="180" step="1" value="0" style="width:110px"> <span id="angVal">0°</span></label>
    <button id="headZoomBtn">머리 확대 맞춤</button>
    <button id="resetBtn">프레임 초기화</button>
    <button id="saveBtn" class="pri">💾 anchors.json 저장 (S)</button>
    <span id="status" class="muted"></span>
  </div>
  <div id="wrap"><canvas id="cv"></canvas></div>
</div>
<div id="right">
  <div style="font-weight:700;margin-bottom:8px">현재 프레임: <span id="curFr">-</span></div>
  <div style="margin-bottom:8px">
    <label><input type="checkbox" id="showHigh" checked> High (정수리/번)</label><br>
    <label><input type="checkbox" id="showMid" checked> Mid (투사이드/사이드)</label><br>
    <label><input type="checkbox" id="showLow" checked> Low (로우/땋은머리)</label>
  </div>
  <div id="ptsList"></div>
  <hr style="border-color:#262c3a;margin:10px 0">
  <div class="muted">
    <b>조작법</b><br>
    · 점 6개를 드래그해 위치 맞춤 (L=원, R=마름모)<br>
    · <code>Q</code> / <code>E</code> 또는 슬라이더: 머리 기울기 ±5°<br>
    · <code>A</code> / <code>D</code>: 이전/다음 프레임<br>
    · 휠: 확대/축소 · 우클릭 드래그: 이동<br>
    · <code>S</code>: <code>anchors.json</code> 즉시 저장
  </div>
</div>
<script>
const META = [
  ["high_L","#fbbf24","● High L"],["high_R","#f59e0b","◆ High R"],
  ["mid_L","#22d3ee","● Mid L"],["mid_R","#06b6d4","◆ Mid R"],
  ["low_L","#f472b6","● Low L"],["low_R","#d946ef","◆ Low R"]
];
let style="", frames=[], anchors={}, idx=0, img=new Image(), zoom=1.5, panX=0, panY=0, dragPt=null, panDrag=null;
const cv=document.getElementById("cv"), ctx=cv.getContext("2d"), wrap=document.getElementById("wrap");

async function init(){
  const r = await fetch("/api/data"); const d = await r.json();
  style=d.style; anchors=d.anchors; frames=Object.keys(anchors.frames);
  document.getElementById("stName").textContent=style;
  renderList(); selectFrame(0, true);
}
function isAction(f){ return /^(backfall|getup|goesdown|down_appeal|hit_|lose|back|sway)/.test(f); }
function renderList(){
  const flt=document.getElementById("fltAction").checked;
  const el=document.getElementById("frames"); el.innerHTML="";
  frames.forEach((f,i)=>{
    if(flt && !isAction(f)) return;
    const div=document.createElement("div");
    div.className="fi"+(i===idx?" act":"");
    const ed=anchors.frames[f]?.edited ? '<span class="ed">✓</span>' : '';
    div.innerHTML=`<span>${f}</span>${ed}`;
    div.onclick=()=>selectFrame(i, true);
    el.appendChild(div);
  });
}
function selectFrame(i, fitHead=false){
  idx=(i+frames.length)%frames.length; const f=frames[idx];
  document.getElementById("curFr").textContent=f;
  const e=anchors.frames[f]; document.getElementById("ang").value=e.ang||0;
  document.getElementById("angVal").textContent=(e.ang||0)+"°";
  img=new Image();
  img.onload=()=>{ if(fitHead) zoomToHead(); else draw(); };
  img.src="/api/img?frame="+encodeURIComponent(f);
  renderList(); renderPts();
}
function zoomToHead(){
  const f=frames[idx], e=anchors.frames[f];
  const xs=META.map(m=>e[m[0]][0]), ys=META.map(m=>e[m[0]][1]);
  const cx=(Math.min(...xs)+Math.max(...xs))/2, cy=(Math.min(...ys)+Math.max(...ys))/2;
  zoom=1.8; document.getElementById("zoom").value=zoom;
  cv.width=wrap.clientWidth; cv.height=wrap.clientHeight;
  panX=cv.width/2 - cx*zoom; panY=cv.height/2 - cy*zoom; draw();
}
function visibleKey(k){
  if(k.startsWith("high") && !document.getElementById("showHigh").checked) return false;
  if(k.startsWith("mid") && !document.getElementById("showMid").checked) return false;
  if(k.startsWith("low") && !document.getElementById("showLow").checked) return false;
  return true;
}
function renderPts(){
  const e=anchors.frames[frames[idx]], el=document.getElementById("ptsList"); el.innerHTML="";
  META.forEach(([k,col,lbl])=>{
    const [x,y]=e[k];
    el.innerHTML+=`<div class="pt-row"><span><span class="dot" style="background:${col}"></span>${lbl}</span><code>${Math.round(x)}, ${Math.round(y)}</code></div>`;
  });
}
function draw(){
  cv.width=wrap.clientWidth; cv.height=wrap.clientHeight;
  ctx.fillStyle="#171b24"; ctx.fillRect(0,0,cv.width,cv.height);
  ctx.save(); ctx.translate(panX, panY); ctx.scale(zoom, zoom);
  if(img.complete && img.naturalWidth){
    ctx.fillStyle="#222633"; ctx.fillRect(0,0,img.naturalWidth,img.naturalHeight);
    ctx.drawImage(img,0,0);
  }
  const e=anchors.frames[frames[idx]];
  // Head up vector arrow from mid midpoint
  const mx=(e.mid_L[0]+e.mid_R[0])/2, my=(e.mid_L[1]+e.mid_R[1])/2;
  const rad=(e.ang||0)*Math.PI/180, ux=Math.sin(rad), uy=-Math.cos(rad);
  ctx.strokeStyle="#ffffffcc"; ctx.lineWidth=2/zoom;
  ctx.beginPath(); ctx.moveTo(mx,my); ctx.lineTo(mx+ux*65, my+uy*65); ctx.stroke();
  META.forEach(([k,col])=>{
    if(!visibleKey(k)) return;
    const [x,y]=e[k], r=7/zoom;
    ctx.fillStyle=col; ctx.strokeStyle="#000"; ctx.lineWidth=2/zoom;
    ctx.beginPath();
    if(k.endsWith("_L")){ ctx.arc(x,y,r,0,Math.PI*2); }
    else { ctx.moveTo(x,y-r*1.2); ctx.lineTo(x+r*1.2,y); ctx.lineTo(x,y+r*1.2); ctx.lineTo(x-r*1.2,y); ctx.closePath(); }
    ctx.fill(); ctx.stroke();
  });
  ctx.restore();
}
function toImg(ev){ const rc=cv.getBoundingClientRect(); return [(ev.clientX-rc.left-panX)/zoom, (ev.clientY-rc.top-panY)/zoom]; }
cv.oncontextmenu=e=>e.preventDefault();
cv.onmousedown=ev=>{
  if(ev.button===2){ panDrag={x:ev.clientX-panX, y:ev.clientY-panY}; return; }
  const [ix,iy]=toImg(ev), e=anchors.frames[frames[idx]]; let best=null, bd=18/zoom;
  META.forEach(([k])=>{ if(!visibleKey(k)) return; const d=Math.hypot(e[k][0]-ix,e[k][1]-iy); if(d<bd){bd=d;best=k;} });
  if(best) dragPt=best;
};
window.onmousemove=ev=>{
  if(panDrag){ panX=ev.clientX-panDrag.x; panY=ev.clientY-panDrag.y; draw(); return; }
  if(!dragPt) return;
  const [ix,iy]=toImg(ev), e=anchors.frames[frames[idx]];
  e[dragPt]=[Math.round(ix*10)/10, Math.round(iy*10)/10]; e.edited=true;
  draw(); renderPts(); renderList();
};
window.onmouseup=()=>{ dragPt=null; panDrag=null; };
cv.onwheel=ev=>{
  ev.preventDefault(); const [ix,iy]=toImg(ev);
  zoom=Math.max(0.4, Math.min(5, zoom*(ev.deltaY<0?1.15:0.87)));
  document.getElementById("zoom").value=zoom;
  const rc=cv.getBoundingClientRect(); panX=ev.clientX-rc.left-ix*zoom; panY=ev.clientY-rc.top-iy*zoom; draw();
};
document.getElementById("zoom").oninput=ev=>{ zoom=parseFloat(ev.target.value); draw(); };
document.getElementById("ang").oninput=ev=>{ const e=anchors.frames[frames[idx]]; e.ang=parseFloat(ev.target.value); e.edited=true; document.getElementById("angVal").textContent=e.ang+"°"; draw(); renderList(); };
document.getElementById("fltAction").onchange=renderList;
["showHigh","showMid","showLow"].forEach(id=>document.getElementById(id).onchange=draw);
document.getElementById("headZoomBtn").onclick=zoomToHead;
document.getElementById("prevBtn").onclick=()=>selectFrame(idx-1,true);
document.getElementById("nextBtn").onclick=()=>selectFrame(idx+1,true);
document.getElementById("resetBtn").onclick=async()=>{
  const r=await fetch("/api/reset?frame="+encodeURIComponent(frames[idx]));
  anchors.frames[frames[idx]]=await r.json(); selectFrame(idx,true);
};
async function saveAll(){
  const r=await fetch("/api/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(anchors)});
  const d=await r.json(); document.getElementById("status").textContent="저장됨: "+d.path;
}
document.getElementById("saveBtn").onclick=saveAll;
window.onkeydown=ev=>{
  if(ev.key==="a"||ev.key==="ArrowLeft") selectFrame(idx-1,true);
  else if(ev.key==="d"||ev.key==="ArrowRight") selectFrame(idx+1,true);
  else if(ev.key==="q"){ const e=anchors.frames[frames[idx]]; e.ang=Math.round(((e.ang||0)-5)*10)/10; e.edited=true; selectFrame(idx,false); }
  else if(ev.key==="e"){ const e=anchors.frames[frames[idx]]; e.ang=Math.round(((e.ang||0)+5)*10)/10; e.edited=true; selectFrame(idx,false); }
  else if(ev.key==="s"){ ev.preventDefault(); saveAll(); }
};
window.onresize=draw;
init();
</script></body></html>
"""


def run_server(style: str, out_path: str, port: int, open_browser: bool):
    data, resolved_path = gmf.load_or_init_anchors(style, out_path)
    state = {"data": data, "path": resolved_path}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(u.query)
            if u.path == "/":
                return self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            if u.path == "/api/data":
                return self._send(200, json.dumps({"style": style, "anchors": state["data"]}).encode("utf-8"), "application/json")
            if u.path == "/api/img":
                fr = qs.get("frame", [""])[0]
                p = os.path.join(gmf.SEED_ROOT, style, f"seed-{style}-{fr}.png")
                if not os.path.isfile(p):
                    return self._send(404, b"not found", "text/plain")
                with open(p, "rb") as f:
                    return self._send(200, f.read(), "image/png")
            if u.path == "/api/reset":
                fr = qs.get("frame", [""])[0]
                mp = os.path.join(gmf.SEED_ROOT, style, f"seed-{style}-{fr}-material.png")
                from PIL import Image
                import numpy as np
                with Image.open(mp) as im_m:
                    pts = gmf.default_frame_anchors(np.asarray(im_m.convert("RGB")))
                state["data"]["frames"][fr] = pts
                return self._send(200, json.dumps(pts).encode("utf-8"), "application/json")
            return self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/save":
                return self._send(404, b"not found", "text/plain")
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            state["data"] = body
            os.makedirs(os.path.dirname(state["path"]), exist_ok=True)
            with open(state["path"], "w", encoding="utf-8") as f:
                json.dump(body, f, indent=2, ensure_ascii=False)
            return self._send(200, json.dumps({"ok": True, "path": state["path"]}).encode("utf-8"), "application/json")

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"Anchor Picker ({style}) -> {url} | save path: {resolved_path}", flush=True)
    if open_browser:
        webbrowser.open(url)
    srv.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Browser 6-point hair anchor picker for BloomBlow seeds")
    p.add_argument("--style", default="long")
    p.add_argument("--out", default="")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()
    run_server(args.style, args.out, args.port, not args.no_browser)
