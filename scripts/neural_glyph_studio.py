"""Private localhost UI for the trained neural-glyph puzzle generator."""
from __future__ import annotations
import argparse
import json
import re
import sys
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
SEEDS=["hr_2807a9ef937b_011","hr_c71c550ba977_007"]
FILES={"puzzle-preview.png":"image/png","motif-targets.png":"image/png",
       "targets-over-seams.png":"image/png","prototype-report.json":"application/json",
       "svg-audit.json":"application/json","piece-provenance.json":"application/json",
       "REVIEW-ONLY-common-line-cut.svg":"image/svg+xml","closed-pieces.svg":"image/svg+xml",
       "partition.json":"application/json","outline.svg":"image/svg+xml"}
RUNS=ROOT/"runs"
NAME=re.compile(r"neural-glyphs-(?:archive|latent)-[A-Za-z0-9_-]+")

PAGE="""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Glyph / Puzzle</title>
<style>
:root{font-family:Arial,Helvetica,sans-serif;color:#111;background:#fff}
*{box-sizing:border-box}body{margin:0;padding:32px 5vw}header{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #111;padding-bottom:14px}
h1{font-size:clamp(30px,5vw,58px);letter-spacing:-.065em;margin:0}small{font-size:12px;color:#555}
main{display:grid;grid-template-columns:250px minmax(0,1fr);gap:32px;margin-top:24px}
label{display:block;font-size:12px;margin:18px 0 5px;text-transform:uppercase;letter-spacing:.08em}input,select,button{width:100%;padding:10px;font:inherit;background:#fff;color:#111;border:1px solid #999;border-radius:0}
input:focus,select:focus{outline:2px solid #111}button{background:#111;color:#fff;cursor:pointer;font-weight:bold;margin-top:20px}button:disabled{opacity:.45;cursor:wait}#status{font-size:12px;line-height:1.5;margin-top:12px;white-space:pre-wrap}
#result{min-height:450px;border:1px solid #ddd;padding:14px;display:flex;align-items:center;justify-content:center;position:relative}#board{width:100%;height:auto;max-height:78vh;object-fit:contain}
#targets{width:100%;margin-top:18px}nav{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;margin-top:14px}a{color:#111}#metrics{font-size:12px;margin:8px 0;line-height:1.5}
@media(max-width:700px){body{padding:18px}main{grid-template-columns:1fr;gap:16px}#result{min-height:260px}header small{display:none}}
</style><header><h1>Glyph / Puzzle</h1><small>PRIVATE NEURAL SHAPE LAB</small></header>
<main><aside>
<label for="run">Existing composition</label><select id="run"></select>
<label for="mode">Shape source</label><select id="mode"><option value="archive">Original archive figures</option><option value="latent">Learned variants</option></select>
<label for="reference1">Reference A</label><input id="reference1" value="hr_2807a9ef937b_011" list="catalog">
<label for="reference2">Reference B</label><input id="reference2" value="hr_c71c550ba977_007" list="catalog">
<datalist id="catalog"></datalist>
<label for="count">Piece count</label><input type="number" id="count" value="16" min="4" max="40">
<label for="seed">Seed</label><input id="seed" type="number" value="42" min="0" max="2147483647">
<button id="make">Generate puzzle</button><div id="status" role="status"></div>
</aside><section><div id="result"><img id="board" alt="Assembled puzzle"></div><img id="targets" alt="Source motif silhouettes">
<div id="metrics"></div><nav id="links"></nav></section></main>
<script>
const el=id=>document.getElementById(id);let runs=[];
async function get(url){const r=await fetch(url);if(!r.ok)throw Error(await r.text());return r.json()}
function url(run,file){return '/output/'+encodeURIComponent(run)+'/'+encodeURIComponent(file)}
async function display(run){
 if(!run)return;
 el('board').src=url(run,'puzzle-preview.png');el('targets').src=url(run,'motif-targets.png');
 const report=await get(url(run,'prototype-report.json'));
 const failed=Object.entries({...report.gates,...(report.svg_and_tip_gates||{})}).filter(([k,v])=>!v).map(([k])=>k);
 el('metrics').textContent=report.piece_count+' pieces | Core IoU '+report.mean_filled_core_iou.toFixed(3)+' | Research prototype'+(failed.length?' | Unpassed: '+failed.join(', '):' | Preflight passed; not manufacturing approval');
 const links=el('links');links.replaceChildren();
 for(const [file,title] of [['REVIEW-ONLY-common-line-cut.svg','Review cut SVG'],['closed-pieces.svg','Closed pieces SVG'],['targets-over-seams.png','Target comparison'],['piece-provenance.json','Provenance'],['prototype-report.json','Audit report']]){
  const a=document.createElement('a');a.href=url(run,file);a.textContent=title;a.target='_blank';links.append(a)
 }
}
async function refresh(preferred){
 runs=await get('/api/runs');const menu=el('run');menu.replaceChildren();
 for(const name of runs){const o=document.createElement('option');o.value=name;o.textContent=name;menu.append(o)}
 if(preferred&&runs.includes(preferred))menu.value=preferred;
 if(menu.value)await display(menu.value)
}
el('run').onchange=()=>display(el('run').value).catch(e=>el('status').textContent=e.message);
el('make').onclick=async()=>{
 const b=el('make');b.disabled=true;el('status').textContent='Generating from the trained model and validating shared-edge geometry…';
 try{
  const data={mode:el('mode').value,count:Number(el('count').value),seed:Number(el('seed').value),
              references:[el('reference1').value.trim(),el('reference2').value.trim()].filter(Boolean)};
  const r=await fetch('/api/build',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const v=await r.json();if(!r.ok)throw Error(v.error||'Build failed');
  await refresh(v.run);el('status').textContent=v.exit_code===0?'Preflight passed. Review only.':'Prototype saved; review failed gates before cutting.';
 }catch(e){el('status').textContent=e.message}finally{b.disabled=false}
};
(async()=>{try{
 const catalog=await get('/api/catalog');
 for(const r of catalog){const o=document.createElement('option');o.value=r.figure_id;o.label=r.category+' / '+(r.site||'');el('catalog').append(o)}
 await refresh('neural-glyphs-archive-16-refined')
}catch(e){el('status').textContent=e.message}})();
</script></html>"""


def validate_request(data,valid):
    if not isinstance(data,dict) or set(data)!={"mode","count","seed","references"}:
        raise ValueError("Invalid request fields")
    mode,count,seed,refs=data["mode"],data["count"],data["seed"],data["references"]
    if mode not in ("archive","latent"):raise ValueError("Invalid shape mode")
    if type(count) is not int or not 4<=count<=40:raise ValueError("Choose 4–40 pieces")
    if type(seed) is not int or not 0<=seed<=2147483647:raise ValueError("Invalid seed")
    if not isinstance(refs,list) or not 1<=len(refs)<=min(4,count) or any(not isinstance(x,str) or x not in valid for x in refs) or len(set(refs))!=len(refs):
        raise ValueError("Choose distinct valid reference IDs")
    return mode,count,seed,refs


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--port",type=int,default=8765)
    args=ap.parse_args()
    model=args.model.resolve()
    catalog=json.loads((model/"sources.json").read_text(encoding="utf-8"))
    valid={r["figure_id"] for r in catalog}
    public=[{k:r.get(k,"") for k in ("figure_id","category","site")} for r in catalog]
    class Handler(BaseHTTPRequestHandler):
        def respond(self,body,typ,status=200):
            if isinstance(body,str):body=body.encode("utf-8")
            self.send_response(status);self.send_header("Content-Type",typ)
            self.send_header("Content-Length",str(len(body)));self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff");self.end_headers();self.wfile.write(body)
        def json(self,value,status=200):self.respond(json.dumps(value,ensure_ascii=False),"application/json; charset=utf-8",status)
        def do_GET(self):
            path=urlsplit(self.path).path
            if path=="/":self.respond(PAGE,"text/html; charset=utf-8")
            elif path=="/api/catalog":self.json(public)
            elif path=="/api/runs":self.json(sorted((d.name for d in RUNS.iterdir() if NAME.fullmatch(d.name) and (d/"prototype-report.json").is_file()),reverse=True))
            elif path.startswith("/output/"):
                from urllib.parse import unquote
                fields=path.split("/")
                if len(fields)!=4:self.send_error(404);return
                name,file=map(unquote,fields[2:])
                if not NAME.fullmatch(name) or file not in FILES:self.send_error(404);return
                p=RUNS/name/file
                if not p.is_file() or not p.resolve().is_relative_to(RUNS.resolve()):self.send_error(404);return
                self.respond(p.read_bytes(),FILES[file])
            else:self.send_error(404)
        def do_POST(self):
            if self.path!="/api/build":self.send_error(404);return
            # Local app only; reject cross-site POSTs from arbitrary websites.
            origin=self.headers.get("Origin")
            if origin and origin not in {f"http://127.0.0.1:{args.port}",f"http://localhost:{args.port}"}:
                self.json({"error":"Cross-origin build rejected"},403);return
            if self.headers.get_content_type()!="application/json":
                self.json({"error":"JSON required"},415);return
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 1<=n<=4096:raise ValueError("Invalid request size")
                mode,count,seed,refs=validate_request(json.loads(self.rfile.read(n)),valid)
            except (ValueError,TypeError,KeyError) as exc:
                self.json({"error":str(exc)},400);return
            name=f"neural-glyphs-{mode}-{count}-{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{uuid4().hex[:6]}"
            out=RUNS/name
            command=[sys.executable,str(ROOT/"scripts/neural_glyph_puzzle.py"),"build","--model",str(model),"--out",str(out),"--mode",mode,"--pieces",str(count),"--seed",str(seed)]
            for ref in refs:command.extend(["--reference",ref])
            result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace")
            if (out/"prototype-report.json").is_file() and result.returncode in (0,2):
                (out/"studio-build.log").write_text(result.stdout+"\n"+result.stderr,encoding="utf-8")
                self.json({"run":name,"exit_code":result.returncode})
            else:self.json({"error":("Build failed: "+(result.stderr or result.stdout)[-1500:])},500)
    with HTTPServer(("127.0.0.1",args.port),Handler) as server:
        print(f"Open http://127.0.0.1:{args.port}/ on this computer. Ctrl-C to stop.",flush=True)
        server.serve_forever()


if __name__=="__main__":main()
