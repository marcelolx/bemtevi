"""Local browser live-microphone & long-form tester for Bem-te-vi v2 (zero PyTorch required)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from bemtevi.runtime import DEFAULT_VARIANT, SAMPLE_RATE, BemTeVi, load_audio_16k

_LOCK = threading.Lock()
_ASR: BemTeVi | None = None
_WHISPER_CACHE: dict[str, object] = {}


def _get_whisper(size: str):
    if size not in _WHISPER_CACHE:
        from faster_whisper import WhisperModel
        _WHISPER_CACHE[size] = WhisperModel(size, device="cpu", compute_type="int8")
    return _WHISPER_CACHE[size]


def _transcribe(raw: bytes, mode: str, compare_base: bool) -> dict:
    assert _ASR is not None
    wav = load_audio_16k(raw)
    dur = len(wav) / float(SAMPLE_RATE)
    results = []
    with _LOCK:
        res = _ASR.transcribe_array(wav, mode=mode)
        eff_mode = res["mode"]
        vtag = {
            "mckp75": "Bem-te-vi v2.0 MCKP75",
            "w4a8": "Bem-te-vi v2.0 W4A8",
            "v1": "Bem-te-vi v1.0 W4A8",
        }.get(_ASR.variant, f"Bem-te-vi ({_ASR.variant})")
        mtag = {
            "beam_lm": "Beam4 + PT-BR LM + ILM",
            "beam": "Beam4, No LM",
            "greedy": "Greedy, Zero LM",
        }.get(eff_mode, eff_mode)
        sz = round(_ASR.bundle_mib + (_ASR.lm_mib if eff_mode == "beam_lm" else 0.0), 2)
        results.append({
            "model": f"{vtag} ({mtag})",
            "size_mb": sz,
            "text": res["text"],
            "latency_ms": round(res["wall_sec"] * 1000.0, 1),
            "xrt": res["xrt"],
            "n_chunks": res["n_chunks"],
            "chunks": res["chunks"] if res["n_chunks"] > 1 else [],
            "primary": True,
        })
        if compare_base:
            try:
                wm = _get_whisper("base")
                t0 = time.perf_counter()
                segs, _ = wm.transcribe(wav, language="pt", beam_size=1, vad_filter=False)
                txt = " ".join(s.text.strip() for s in segs).strip()
                dt = time.perf_counter() - t0
                results.append({
                    "model": "faster-whisper-base-int8",
                    "size_mb": 138.5,
                    "text": txt,
                    "latency_ms": round(dt * 1000.0, 1),
                    "xrt": round(dur / max(1e-6, dt), 1),
                    "n_chunks": 1,
                    "chunks": [],
                    "primary": False,
                })
            except Exception as exc:
                results.append({
                    "model": "faster-whisper-base-int8 (install `bemtevi[compare]`)",
                    "size_mb": 138.5,
                    "text": f"[Unavailable: {exc}]",
                    "latency_ms": 0.0,
                    "xrt": 0.0,
                    "n_chunks": 0,
                    "chunks": [],
                    "primary": False,
                })
    return {"duration_sec": round(dur, 2), "results": results}


HTML_PAGE_TEMPLATE = r"""<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Bem-te-vi v2 — Brazilian Portuguese Edge ASR</title>
  <style>
    :root { --bg:#0b0f17; --panel:#131a27; --panel-2:#1a2335; --border:#26324a; --text:#eef2f9; --muted:#8ea0be; --accent:#22c55e; --accent-2:#38bdf8; --danger:#ef4444; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Inter,sans-serif; background:radial-gradient(circle at top,#121b2e 0%,var(--bg) 60%); color:var(--text); min-height:100vh; padding:28px 18px 60px; }
    .wrap { max-width:940px; margin:0 auto; }
    header { display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; margin-bottom:22px; }
    h1 { margin:0; font-size:1.75rem; letter-spacing:-0.02em; }
    h1 span { color:var(--accent); }
    .sub { color:var(--muted); font-size:0.92rem; margin-top:4px; }
    .pill { display:inline-flex; align-items:center; gap:6px; background:rgba(34,197,94,0.12); border:1px solid rgba(34,197,94,0.35); color:#86efac; border-radius:999px; padding:5px 12px; font-size:0.8rem; font-weight:600; }
    .card { background:var(--panel); border:1px solid var(--border); border-radius:16px; padding:22px; box-shadow:0 14px 40px rgba(0,0,0,0.35); margin-bottom:18px; }
    .controls { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
    button.rec { appearance:none; border:none; cursor:pointer; display:inline-flex; align-items:center; gap:10px; padding:13px 22px; border-radius:12px; font-size:0.98rem; font-weight:700; background:var(--accent); color:#052e16; box-shadow:0 6px 20px rgba(34,197,94,0.3); }
    button.rec.recording { background:var(--danger); color:#fff; box-shadow:0 0 0 6px rgba(239,68,68,0.22); }
    .dot { width:11px; height:11px; border-radius:50%; background:currentColor; }
    .opts { display:flex; align-items:center; gap:14px; flex-wrap:wrap; margin-left:auto; font-size:0.86rem; color:var(--muted); }
    .opts label { display:inline-flex; align-items:center; gap:6px; cursor:pointer; }
    select { background:var(--panel-2); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:7px 10px; font-size:0.85rem; }
    .meter-wrap { margin-top:16px; height:10px; background:var(--panel-2); border-radius:999px; overflow:hidden; border:1px solid var(--border); }
    .meter { height:100%; width:0%; background:linear-gradient(90deg,var(--accent),var(--accent-2)); transition:width 60ms linear; }
    .status-row { display:flex; justify-content:space-between; align-items:center; margin-top:10px; font-size:0.85rem; color:var(--muted); }
    .dropzone { margin-top:14px; border:1px dashed var(--border); border-radius:12px; padding:13px 16px; text-align:center; color:var(--muted); font-size:0.86rem; cursor:pointer; }
    .dropzone:hover,.dropzone.drag { border-color:var(--accent-2); background:rgba(56,189,248,0.06); color:var(--text); }
    .res-box { background:var(--panel-2); border:1px solid var(--border); border-radius:12px; padding:15px 17px; margin-top:10px; }
    .res-box.primary { border-color:rgba(34,197,94,0.55); background:linear-gradient(180deg,rgba(34,197,94,0.08),var(--panel-2)); }
    .res-head { display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:8px; }
    .res-name { font-weight:700; font-size:0.93rem; display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
    .badge { font-size:0.74rem; padding:2px 8px; border-radius:999px; background:#0f172a; border:1px solid var(--border); color:var(--muted); }
    .badge.fast { color:#86efac; border-color:rgba(34,197,94,0.4); }
    .res-text { font-size:1.15rem; line-height:1.5; white-space:pre-wrap; }
    .chunks { margin-top:10px; padding-top:8px; border-top:1px solid var(--border); font-size:0.82rem; color:var(--muted); display:flex; flex-direction:column; gap:4px; }
    .chunk-ts { color:var(--accent-2); font-family:ui-monospace,Consolas,monospace; margin-right:6px; }
    .copy-btn { background:transparent; color:var(--muted); border:1px solid var(--border); border-radius:7px; padding:4px 9px; font-size:0.78rem; cursor:pointer; }
    .hist-item { border-top:1px solid var(--border); padding-top:14px; margin-top:14px; }
    .hist-item:first-child { border-top:none; padding-top:0; margin-top:0; }
    audio { width:100%; height:34px; margin-bottom:8px; filter:invert(0.92) hue-rotate(180deg); }
    kbd { background:var(--panel-2); border:1px solid var(--border); border-radius:5px; padding:1px 6px; font-size:0.78rem; color:var(--text); }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1><span>Bem-te-vi</span> — Brazilian Portuguese Edge ASR</h1>
        <div class="sub">__SUBTITLE__ &bull; Pause-aware long-form chunking &bull; 100% Local CPU</div>
      </div>
      <div class="pill">Ready &bull; __PILL_SIZE__</div>
    </header>
    <div class="card">
      <div class="controls">
        <button id="recBtn" class="rec"><span class="dot"></span><span id="recLabel">Start Recording</span></button>
        <div class="opts">
          <label>Decode:
            <select id="modeSel">
              __MODE_OPTIONS__
            </select>
          </label>
          <label><input type="checkbox" id="cmpBase" /> Compare faster-whisper-base (138 MB)</label>
        </div>
      </div>
      <div class="meter-wrap"><div id="meter" class="meter"></div></div>
      <div class="status-row">
        <span id="status">Press <kbd>Space</kbd> or click <strong>Start Recording</strong> and speak in Brazilian Portuguese.</span>
        <span id="timer">0.0s</span>
      </div>
      <div id="dropzone" class="dropzone">
        Or <strong>drop / click to upload</strong> any <code>.wav</code>, <code>.flac</code>, <code>.ogg</code>, or <code>.mp3</code> (supports multi-minute audio automatically)
        <input id="fileInput" type="file" accept="audio/*" style="display:none" />
      </div>
    </div>
    <div id="outputCard" class="card" style="display:none"><div id="history"></div></div>
  </div>
<script>
const recBtn=document.getElementById('recBtn'), recLabel=document.getElementById('recLabel'), statusEl=document.getElementById('status'), timerEl=document.getElementById('timer'), meterEl=document.getElementById('meter'), dropzone=document.getElementById('dropzone'), fileInput=document.getElementById('fileInput'), outputCard=document.getElementById('outputCard'), historyEl=document.getElementById('history'), modeSel=document.getElementById('modeSel'), cmpBase=document.getElementById('cmpBase');
let audioCtx=null, mediaStream=null, sourceNode=null, procNode=null, pcmChunks=[], recording=false, recStart=0, timerInt=null;
function encodeWav16k(chunks, sr){
  let total=0; for(const c of chunks) total+=c.length;
  const merged=new Float32Array(total); let off=0; for(const c of chunks){ merged.set(c,off); off+=c.length; }
  const targetSr=16000; let samples=merged;
  if(sr!==targetSr){ const ratio=sr/targetSr, n=Math.round(merged.length/ratio); samples=new Float32Array(n); for(let i=0;i<n;i++){ const idx=i*ratio, i0=Math.floor(idx), i1=Math.min(merged.length-1,i0+1), f=idx-i0; samples[i]=merged[i0]*(1-f)+merged[i1]*f; } }
  const buf=new ArrayBuffer(44+samples.length*2), v=new DataView(buf), ws=(o,s)=>{for(let i=0;i<s.length;i++)v.setUint8(o+i,s.charCodeAt(i));};
  ws(0,'RIFF'); v.setUint32(4,36+samples.length*2,true); ws(8,'WAVE'); ws(12,'fmt '); v.setUint32(16,16,true); v.setUint16(20,1,true); v.setUint16(22,1,true); v.setUint32(24,targetSr,true); v.setUint32(28,targetSr*2,true); v.setUint16(32,2,true); v.setUint16(34,16,true); ws(36,'data'); v.setUint32(40,samples.length*2,true);
  let p=44; for(let i=0;i<samples.length;i++){ const s=Math.max(-1,Math.min(1,samples[i])); v.setInt16(p,s<0?s*0x8000:s*0x7FFF,true); p+=2; }
  return new Blob([buf],{type:'audio/wav'});
}
async function startRec(){
  try{
    mediaStream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true}});
    audioCtx=new (window.AudioContext||window.webkitAudioContext)();
    sourceNode=audioCtx.createMediaStreamSource(mediaStream); procNode=audioCtx.createScriptProcessor(4096,1,1); pcmChunks=[];
    procNode.onaudioprocess=(e)=>{ if(!recording)return; const ch=e.inputBuffer.getChannelData(0); pcmChunks.push(new Float32Array(ch)); let s=0; for(let i=0;i<ch.length;i++)s+=ch[i]*ch[i]; meterEl.style.width=Math.min(100,Math.sqrt(s/ch.length)*380)+'%'; };
    sourceNode.connect(procNode); procNode.connect(audioCtx.destination);
    recording=true; recStart=performance.now(); recBtn.classList.add('recording'); recLabel.textContent='Stop & Transcribe'; statusEl.textContent='Listening...';
    timerInt=setInterval(()=>{ timerEl.textContent=((performance.now()-recStart)/1000).toFixed(1)+'s'; },100);
  }catch(err){ statusEl.textContent='Microphone error: '+err.message; }
}
async function stopRec(){
  if(!recording)return; recording=false; clearInterval(timerInt); meterEl.style.width='0%'; recBtn.classList.remove('recording'); recLabel.textContent='Start Recording';
  const sr=audioCtx?audioCtx.sampleRate:48000;
  if(procNode)procNode.disconnect(); if(sourceNode)sourceNode.disconnect(); if(mediaStream)mediaStream.getTracks().forEach(t=>t.stop()); if(audioCtx)await audioCtx.close();
  await transcribeBlob(encodeWav16k(pcmChunks,sr),'Mic recording');
}
async function transcribeBlob(blob,label){
  statusEl.textContent=`Transcribing (${label})...`;
  const qs=new URLSearchParams({mode:modeSel.value, base:cmpBase.checked?'1':'0'});
  try{
    const resp=await fetch('/api/transcribe?'+qs,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:blob});
    const data=await resp.json(); if(!resp.ok)throw new Error(data.error||'Server error');
    renderResult(blob,label,data); statusEl.textContent=`Done (${data.duration_sec}s audio).`;
  }catch(err){ statusEl.textContent='Error: '+err.message; }
}
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function renderResult(blob,label,data){
  outputCard.style.display='block';
  const item=document.createElement('div'); item.className='hist-item';
  const cards=data.results.map(r=>{
    const cb=r.n_chunks>1?`<span class="badge">${r.n_chunks} chunks</span>`:'';
    const ch=(r.chunks&&r.chunks.length>1)?`<div class="chunks">${r.chunks.map(c=>`<div><span class="chunk-ts">[${c.start_s.toFixed(1)}s–${c.end_s.toFixed(1)}s]</span>${esc(c.text)}</div>`).join('')}</div>`:'';
    return `<div class="res-box ${r.primary?'primary':''}"><div class="res-head"><div class="res-name"><span>${esc(r.model)}</span><span class="badge">${r.size_mb} MiB</span>${cb}<span class="badge fast">${r.latency_ms} ms &bull; ${r.xrt}x RT</span></div><button class="copy-btn" onclick="navigator.clipboard.writeText(${JSON.stringify(r.text)})">Copy</button></div><div class="res-text">${esc(r.text||'(empty)')}</div>${ch}</div>`;
  }).join('');
  item.innerHTML=`<div style="display:flex;justify-content:space-between;color:var(--muted);font-size:0.82rem;margin-bottom:6px;"><span>${esc(label)} &bull; ${data.duration_sec}s</span><span>${new Date().toLocaleTimeString()}</span></div><audio controls src="${URL.createObjectURL(blob)}"></audio>${cards}`;
  historyEl.prepend(item);
}
recBtn.addEventListener('click',()=>recording?stopRec():startRec());
window.addEventListener('keydown',e=>{ if(e.code==='Space'&&!['INPUT','SELECT','BUTTON'].includes(e.target.tagName)){ e.preventDefault(); recording?stopRec():startRec(); } });
dropzone.addEventListener('click',()=>fileInput.click());
fileInput.addEventListener('change',()=>{ if(fileInput.files.length)transcribeBlob(fileInput.files[0],fileInput.files[0].name); fileInput.value=''; });
dropzone.addEventListener('dragover',e=>{ e.preventDefault(); dropzone.classList.add('drag'); });
dropzone.addEventListener('dragleave',()=>dropzone.classList.remove('drag'));
dropzone.addEventListener('drop',e=>{ e.preventDefault(); dropzone.classList.remove('drag'); if(e.dataTransfer.files.length)transcribeBlob(e.dataTransfer.files[0],e.dataTransfer.files[0].name); });
</script>
</body>
</html>
"""


def _render_html() -> bytes:
    assert _ASR is not None
    tot_mib = _ASR.bundle_mib + _ASR.lm_mib
    pill = f"{tot_mib:.2f} MiB Total" if _ASR.lm is not None else f"{_ASR.bundle_mib:.2f} MiB (Zero LM)"
    if _ASR.lm is not None:
        opts = (
            '<option value="beam_lm" selected>Beam4 + PT-BR LM + ILM (Best)</option>'
            '<option value="beam">Beam4 (No LM)</option>'
            '<option value="greedy">Greedy (Fastest)</option>'
        )
    else:
        opts = (
            '<option value="greedy" selected>Greedy (Fastest, 34-38x RT)</option>'
            '<option value="beam">Beam4 (No LM)</option>'
        )
    html = (
        HTML_PAGE_TEMPLATE.replace("__SUBTITLE__", _ASR.description)
        .replace("__PILL_SIZE__", pill)
        .replace("__MODE_OPTIONS__", opts)
    )
    return html.encode("utf-8")


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f"[bemtevi] {self.address_string()} - {fmt % args}", flush=True)

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        p = urlparse(self.path).path
        if p in ("/", "/index.html"):
            self._send(200, _render_html(), "text/html; charset=utf-8")
        elif p == "/api/health":
            self._send(
                200,
                json.dumps({
                    "ok": True,
                    "variant": _ASR.variant if _ASR else None,
                    "bundle_mib": _ASR.bundle_mib if _ASR else 0.0,
                    "lm_mib": _ASR.lm_mib if _ASR else 0.0,
                }).encode("utf-8"),
                "application/json",
            )
        else:
            self._send(404, b"Not Found", "text/plain")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/transcribe":
            self._send(404, b"Not Found", "text/plain")
            return
        try:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            qs = parse_qs(parsed.query)
            out = _transcribe(raw, mode=qs.get("mode", ["auto"])[0], compare_base=qs.get("base", ["0"])[0] == "1")
            self._send(200, json.dumps(out, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        except Exception as exc:
            self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    model_dir: str | None = None,
    variant: str = DEFAULT_VARIANT,
    threads: int = 4,
) -> None:
    global _ASR
    _ASR = BemTeVi(model_dir=model_dir, variant=variant, threads=threads, load_lm=True)
    _ASR.transcribe_array(np.zeros(SAMPLE_RATE // 2, dtype=np.float32), mode="auto")
    server = ThreadingHTTPServer((host, port), _Handler)
    lm_s = f" + {_ASR.lm_mib:.2f} MiB LM" if _ASR.lm is not None else " (zero LM)"
    print(f"Bem-te-vi web tester [{_ASR.variant}] listening on http://{host}:{port} ({_ASR.bundle_mib:.2f} MiB{lm_s})", flush=True)
    server.serve_forever()
