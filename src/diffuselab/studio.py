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
from .presets import PRESET_LIST, analysis_json, get_preset, simulate, telemetry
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
<label><span class="row"><span>CFG Scale w</span><span id="v_cfg">preset</span></span><input id="cfg" type="range" min="0" max="10" step="0.5" value="1"/></label>
<label><span class="row"><span>Particles</span><span id="v_particles">preset</span></span><input id="particles" type="range" min="100" max="2500" step="50" value="900"/></label>
<label><span class="row"><span>Noise Seed</span><span id="v_seed">preset</span></span><input id="seed" type="range" min="0" max="999" step="1" value="11"/></label>
<div class="btns">
<button id="resetBtn" type="button">Reset to Preset</button><span></span>
<a id="dlPng" class="dl primary" href="#">Export PNG</a><a id="dlJson" class="dl" href="#">Export JSON</a>
</div>
<div class="stats" id="stats">Loading telemetry...</div>
</aside>
<main id="stage" tabindex="-1"><img id="preview" alt="Diffusion trajectory simulation"/></main>
<script>
const ids=["preset","sampler","steps","cfg","particles","seed"];
const el=Object.fromEntries(ids.map(k=>[k,document.getElementById(k)]));
let touched={}, revision=0, timer;
function q(){const p=new URLSearchParams({preset:el.preset.value});
 for(const k of ["steps","cfg","particles","seed"]) if(touched[k]) p.set(k,el[k].value);
 if(el.sampler.value) p.set("sampler",el.sampler.value);
 return p.toString();}
function refresh(delay=0){const s=q(), current=++revision;
 el.cfg.disabled=el.preset.value!=="cfg-guidance-sweep";
 document.getElementById("dlPng").href="/api/render.png?"+s+"&download=1";
 document.getElementById("dlJson").href="/api/analysis.json?"+s;
 document.getElementById("stats").textContent="Calculating...";
 clearTimeout(timer);
 timer=setTimeout(()=>load(s,current),delay);
}
function load(s,current){
 document.getElementById("preview").src="/api/render.png?"+s;
 fetch("/api/analyze?"+s).then(r=>r.json()).then(d=>{
  if(current!==revision)return;
  if(d.error){document.getElementById("stats").textContent=d.error;return;}
  for(const [k,v] of [["steps",d.steps],["cfg",d.cfg_scale],["particles",d.particles],["seed",d.seed]])
    if(!touched[k]){el[k].value=v;}
  document.getElementById("v_steps").textContent=d.steps;
  document.getElementById("v_cfg").textContent=d.cfg_scale;
  document.getElementById("v_particles").textContent=d.particles;
  document.getElementById("v_seed").textContent=d.seed;
  let t="PRESET: "+d.preset+"\\nDISTRIBUTION: "+d.distribution+"\\nSAMPLER: "+d.sampler+
   "\\nSTEPS / NFE: "+d.steps+" / "+d.nfe+"\\nSTRAIGHTNESS: "+d.straightness.toFixed(3)+
   "\\nCHAMFER DIST: "+d.chamfer.toFixed(4)+"\\nSLICED WASSERSTEIN: "+d.sliced_wasserstein.toFixed(4)+
   "\\nMODE COVERAGE: "+d.mode_coverage_pct+"%\\nCFG w: "+d.cfg_scale;
  if(d.sweep){t+="\\n\\nCFG SWEEP";for(const r of d.sweep){t+="\\n w="+r.cfg_scale+"  cluster RMS "+r.cluster_rms.toFixed(3);}}
  document.getElementById("stats").textContent=t;}).catch(()=>{
   if(current===revision)document.getElementById("stats").textContent="Could not load metrics.";
  });
}
for(const k of ids){el[k].addEventListener("input",()=>{
 const slider=el[k].type==="range";
 if(slider){touched[k]=true;document.getElementById("v_"+k).textContent=el[k].value;}
 if(k==="preset"){touched={};} refresh(slider?180:0);});}
document.getElementById("resetBtn").onclick=()=>{touched={};el.sampler.value="";refresh();};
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

    def _send(self, status: int, ctype: str, body: bytes, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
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
            run = simulate(prm["preset"], steps=prm["steps"], cfg_scale=prm["cfg_scale"],
                           particles=prm["particles"], seed=prm["seed"], sampler=prm["sampler"])
        except (ValueError, KeyError) as exc:
            self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"error": str(exc)}).encode())
            return
        name = prm["preset"]
        if parsed.path == "/api/render.png":
            buf = io.BytesIO()
            render_run(run, 960, 600).save(buf, format="PNG")
            dl = f"{name}.png" if "download" in query else None
            self._send(HTTPStatus.OK, "image/png", buf.getvalue(), filename=dl)
        elif parsed.path == "/api/analysis.json":
            body = json.dumps(analysis_json(run), indent=1, allow_nan=False).encode("utf-8")
            self._send(HTTPStatus.OK, "application/json", body, filename=f"{name}-analysis.json")
        else:
            self._send(HTTPStatus.OK, "application/json", json.dumps(telemetry(run), allow_nan=False).encode("utf-8"))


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
