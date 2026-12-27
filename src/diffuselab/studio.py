"""Dark-mode local generative-diffusion web studio for diffuselab (stdlib HTTP server)."""

from __future__ import annotations

import io
import json
import math
from contextlib import suppress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .diffusion import SAMPLERS
from .presets import PRESET_LIST, analysis_json, get_preset, simulate, step_index, telemetry
from .renderer import render_run

_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>diffuselab Studio — Diffusion &amp; Flow Matching Lab</title>
<style>
:root{--bg:#06070c;--panel:#0c0e16;--border:#232a3a;--text:#e8ecf4;--muted:#848ea4;--accent:#ffc85a;--cyan:#46e1f5}
*{box-sizing:border-box}
body{margin:0;font-family:ui-sans-serif,system-ui,sans-serif;background:var(--bg);color:var(--text);display:flex;min-height:100vh}
aside{width:320px;background:var(--panel);border-right:1px solid var(--border);padding:20px;display:flex;flex-direction:column;gap:12px}
h1{margin:0;font-size:20px;letter-spacing:.08em;color:var(--accent)}.sub{color:var(--muted);font-size:12px;margin-top:2px}
label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--muted)}
.row{display:flex;justify-content:space-between;color:var(--text);font-weight:600}
select,input[type=range]{width:100%;background:#080a11;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px}
input[type=range]{padding:0;accent-color:var(--accent)}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:8px}
button,a.dl{background:#141a28;color:var(--text);border:1px solid #34405a;border-radius:6px;padding:9px;font-size:12px;font-weight:600;text-align:center;text-decoration:none;cursor:pointer}
a.dl:not([href]){opacity:.45;cursor:default;pointer-events:none}
a.dl.primary{background:#b8862a;border-color:var(--accent);color:#120c02}
.stats{font-family:ui-monospace,monospace;font-size:11px;color:var(--muted);background:#080a11;border:1px solid var(--border);border-radius:6px;padding:10px;line-height:1.6;white-space:pre-line}
main{flex:1;display:flex;align-items:center;justify-content:center;padding:24px}
#preview{max-width:100%;max-height:86vh;border:1px solid var(--border);border-radius:8px;box-shadow:0 16px 48px rgba(0,0,0,.6)}

:root { color-scheme: dark; }
input:focus-visible, select:focus-visible, textarea:focus-visible,
button:focus-visible, a:focus-visible {
  outline: 3px solid #88dbff;
  outline-offset: 2px;
}
@media (forced-colors: active) {
  :focus-visible { outline-color: Highlight; }
}

nav { display: none; }
aside, main { min-width: 0; }
aside { overflow-wrap: anywhere; }
aside select { min-width: 0; max-width: 100%; text-overflow: ellipsis; }
main img { box-sizing: border-box; min-width: 0; height: auto; object-fit: contain; }
@media (max-width: 800px) {
  body { flex-direction: column; }
  nav {
    position: sticky; top: 0; z-index: 2; display: flex;
    background: #0c111c; border-bottom: 1px solid #30394c;
  }
  nav a {
    flex: 1; text-align: center; padding: 14px 6px; color: #cce7ff;
    font-size: 14px; line-height: 20px; text-underline-offset: 4px;
  }
  nav a:focus-visible { outline-offset: -4px; }
  aside, main {
    width: 100%; box-sizing: border-box; scroll-margin-top: 56px;
  }
  aside { padding: 16px; border-right: 0; }
  aside input[type=range] { margin-inline: 0; min-height: 28px; }
  aside select, aside button { min-height: 38px; }
  main { padding: 12px; flex: none; }
  main img { width: 100%; max-height: none; }
}
</style></head><body>
<nav aria-label="Studio sections">
  <a href="#settings">Settings</a>
  <a href="#stage">Preview</a>
</nav>
<aside id="settings" tabindex="-1">
<div><h1>DIFFUSELAB STUDIO</h1><div class="sub">DDPM · DDIM · Flow Matching · Rectified Flow · CFG · MIT</div></div>
<label>Preset<select id="preset">__OPTIONS__</select></label>
<label>Sampler<select id="sampler"><option value="">preset default</option>__SAMPLERS__</select></label>
<label><span class="row"><span>Integration steps</span><span id="v_steps">preset</span></span><input id="steps" type="range" min="1" max="120" step="1" value="30"/></label>
<label><span class="row"><span>Preview step</span><span id="v_frame">final</span></span><input id="frame" type="range" min="0" max="50" step="1" value="50" disabled/></label>
<label><span class="row"><span>CFG Scale w</span><span id="v_cfg">preset</span></span><input id="cfg" type="range" min="0" max="10" step="0.5" value="1"/></label>
<label><span class="row"><span>Particles</span><span id="v_particles">preset</span></span><input id="particles" type="range" min="100" max="2500" step="50" value="900"/></label>
<label><span class="row"><span>Noise Seed</span><span id="v_seed">preset</span></span><input id="seed" type="range" min="0" max="999" step="1" value="11"/></label>
<div class="btns">
<button id="resetBtn" type="button">Reset to Preset</button><span></span>
<a id="dlPng" class="dl primary" download>Export PNG</a><a id="dlJson" class="dl" download>Export JSON</a>
</div>
<div class="stats" id="stats" role="status">Loading telemetry...</div>
</aside>
<main id="stage" tabindex="-1"><img id="preview" alt="Diffusion trajectory simulation"/></main>
<script>
const ids=["preset","sampler","steps","frame","cfg","particles","seed"];
const el=Object.fromEntries(ids.map(k=>[k,document.getElementById(k)]));
const png=document.getElementById("dlPng"), json=document.getElementById("dlJson");
const stats=document.getElementById("stats");
let touched={}, revision=0, timer, controller, activeUrl;
function query(){
 const p=new URLSearchParams({preset:el.preset.value});
 for(const k of ["steps","cfg","particles","seed"]) if(touched[k]) p.set(k,el[k].value);
 if(el.sampler.value) p.set("sampler",el.sampler.value);
 p.set("progress",touched.frame ? el.frame.valueAsNumber / Number(el.frame.max) : 1);
 return p.toString();
}
function refresh(delay=0){
 const s=query(), current=++revision;
 el.cfg.disabled=el.preset.value!=="cfg-guidance-sweep";
 clearTimeout(timer);
 if(controller) controller.abort();
 if(activeUrl) URL.revokeObjectURL(activeUrl);
 activeUrl=null;
 png.removeAttribute("href");
 json.removeAttribute("href");
 document.getElementById("preview").style.visibility="hidden";
 stats.textContent="Calculating...";
 timer=setTimeout(()=>load(s,current),delay);
}
async function load(s,current){
 controller=new AbortController();
 let url;
 try {
  const response=await fetch("/api/render.png?"+s,{signal:controller.signal});
  if(!response.ok) throw new Error("Preview failed");
  const d=JSON.parse(response.headers.get("X-DiffuseLab-Telemetry"));
  const blob=await response.blob();
  if(current!==revision) return;
  const image=new Image();
  url=URL.createObjectURL(blob);
  image.src=url;
  await image.decode();
  if(current!==revision) return;
  const f=d.frame;
  for(const [k,v] of [["steps",d.steps],["cfg",d.cfg_scale],["particles",d.particles],["seed",d.seed]]){
   el[k].value=v;
   document.getElementById("v_"+k).textContent=v;
  }
  el.frame.max=d.steps;
  el.frame.value=f.step;
  el.frame.disabled=false;
  document.getElementById("v_frame").textContent=f.step+" / "+d.steps;
  let text="PRESET: "+d.preset+"\\nDISTRIBUTION: "+d.distribution+"\\nSAMPLER: "+d.sampler+
   "\\nSTEP: "+f.step+" / "+d.steps+"   t = "+f.time.toFixed(4)+
   "\\nNFE: "+f.nfe+"\\nSTRAIGHTNESS: "+f.straightness.toFixed(3)+
   "\\nCHAMFER DIST: "+f.chamfer.toFixed(4)+"\\nSLICED WASSERSTEIN: "+f.sliced_wasserstein.toFixed(4)+
   "\\nMODE COVERAGE: "+f.mode_coverage_pct+"%\\nCFG w: "+f.cfg_scale;
  if(f.sweep){
   text+="\\n\\nCFG SWEEP";
   for(const r of f.sweep) text+="\\n w="+r.cfg_scale+"  cluster RMS "+r.cluster_rms.toFixed(3);
  }
  stats.textContent=text;
  image.id="preview";
  image.alt=d.preset+", step "+f.step+" of "+d.steps;
  document.getElementById("preview").replaceWith(image);
  png.download=d.preset+"-step-"+f.step+".png";
  png.href=activeUrl=url;
  url=null;
  json.href="/api/analysis.json?"+s;
 } catch {
  if(current===revision) stats.textContent="Could not load the preview. Adjust the controls or reset the preset.";
 } finally {
  if(url) URL.revokeObjectURL(url);
 }
}
function reset(){
 touched={};
 el.sampler.value="";
 el.frame.disabled=true;
 refresh();
}
for(const k of ids) el[k].addEventListener("input",()=>{
 if(k==="preset"){reset();return;}
 const slider=el[k].type==="range";
 if(slider){
  touched[k]=true;
  document.getElementById("v_"+k).textContent=el[k].value;
 }
 if(k==="steps"){
  el.frame.max=el.steps.value;
  if(!touched.frame) el.frame.value=el.steps.value;
 }
 refresh(slider?180:0);
});
document.getElementById("resetBtn").onclick=reset;
refresh();
</script></body></html>"""


def studio_html() -> str:
    options = "\n".join(f'<option value="{p.key}">{p.title}</option>' for p in PRESET_LIST)
    samplers = "".join(f'<option value="{s}">{s}</option>' for s in SAMPLERS)
    return _HTML.replace("__OPTIONS__", options).replace("__SAMPLERS__", samplers)


def parse_params(query: dict[str, list[str]]) -> dict:
    preset = query.get("preset", [PRESET_LIST[0].key])[0]
    get_preset(preset)

    def f(name: str) -> float | None:
        if name not in query or query[name][0] == "":
            return None
        number = float(query[name][0])
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite")
        return number

    def clamp(v: float | None, lo: float, hi: float) -> float | None:
        return None if v is None else min(max(v, lo), hi)

    steps = clamp(f("steps"), 1, 400)
    particles = clamp(f("particles"), 50, 3000)
    raw_seed = query.get("seed", [""])[0]
    seed = int(raw_seed) if raw_seed else None
    sampler = query.get("sampler", [""])[0] or None
    if sampler is not None and sampler not in SAMPLERS:
        raise ValueError(f"unknown sampler {sampler!r}")
    return {
        "preset": preset,
        "steps": None if steps is None else int(steps),
        "cfg_scale": clamp(f("cfg"), 0.0, 15.0),
        "particles": None if particles is None else int(particles),
        "seed": seed,
        "sampler": sampler,
    }


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send(self, status: int, ctype: str, body: bytes, filename: str | None = None,
              *, report: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        if report is not None:
            self.send_header("X-DiffuseLab-Telemetry", json.dumps(report, separators=(",", ":"), allow_nan=False))
        # Changing settings can cancel a preview while its replacement is rendering.
        with suppress(BrokenPipeError, ConnectionResetError):
            self.end_headers()
            self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", studio_html().encode("utf-8"))
            return
        if parsed.path not in ("/api/render.png", "/api/analysis.json", "/api/analyze"):
            self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not found"}')
            return
        try:
            prm = parse_params(query)
            progress = None
            if "progress" in query:
                if len(query["progress"]) != 1:
                    raise ValueError("Specify one progress value")
                progress = float(query["progress"][0])
                if not math.isfinite(progress) or not 0 <= progress <= 1:
                    raise ValueError("progress must be finite and between 0 and 1")
            run = simulate(prm["preset"], steps=prm["steps"], cfg_scale=prm["cfg_scale"],
                           particles=prm["particles"], seed=prm["seed"], sampler=prm["sampler"])
        except (ValueError, KeyError) as exc:
            self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"error": str(exc)}).encode())
            return
        name = prm["preset"]
        if progress is not None:
            name += f"-step-{step_index(progress, run.preset.steps)}"
        if parsed.path == "/api/render.png":
            buf = io.BytesIO()
            render_run(run, 960, 600, progress=1.0 if progress is None else progress).save(buf, format="PNG")
            dl = f"{name}.png" if "download" in query else None
            self._send(HTTPStatus.OK, "image/png", buf.getvalue(), filename=dl,
                       report=telemetry(run, progress=progress))
        elif parsed.path == "/api/analysis.json":
            body = json.dumps(analysis_json(run, progress=progress), indent=1, allow_nan=False).encode("utf-8")
            self._send(HTTPStatus.OK, "application/json", body, filename=f"{name}-analysis.json")
        else:
            body = json.dumps(telemetry(run, progress=progress), allow_nan=False).encode("utf-8")
            self._send(HTTPStatus.OK, "application/json", body)


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = create_server(host, port)
    print(f"diffuselab studio running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["StudioHandler", "create_server", "parse_params", "run_studio", "studio_html"]
