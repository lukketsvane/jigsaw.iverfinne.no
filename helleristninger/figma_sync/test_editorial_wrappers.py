"""Verify editorial script payload preservation, palette binding and rebuild guards."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from helleristninger.figma_sync.build_figma_sync import (
    JS_PREAMBLE, MAX_SCRIPT_CHARS, refresh_existing_scripts,
)

SYNC = Path(__file__).resolve().parent


def test_editorial_refresh_is_idempotent_and_manifest_is_exact(tmp_path):
    manifest = json.loads((SYNC / "manifest.json").read_text(encoding="utf-8"))
    before = {}
    for entry in manifest["scripts"]:
        path = SYNC / entry["file"]
        script = path.read_text(encoding="utf-8")
        assert script.startswith(JS_PREAMBLE)
        assert len(script) == entry["chars"] <= MAX_SCRIPT_CHARS
        assert len(script.encode("utf-8")) == entry["bytes_utf8"]
        assert "await linkCreatedPaintStyles()" in script
        assert "ch.remove()" not in script
        before[path.name] = script
        shutil.copyfile(path, tmp_path / path.name)
    shutil.copyfile(SYNC / "manifest.json", tmp_path / "manifest.json")
    assert refresh_existing_scripts(tmp_path) == manifest
    assert {name: (tmp_path / name).read_text(encoding="utf-8") for name in before} == before
    node = shutil.which("node")
    if node:
        program = """
const fs=require('fs');
const path=require('path');
const dir=process.argv[1];
const manifest=JSON.parse(fs.readFileSync(path.join(dir,'manifest.json'),'utf8'));
const AsyncFunction=Object.getPrototypeOf(async function(){}).constructor;
for(const s of manifest.scripts) new AsyncFunction(fs.readFileSync(path.join(dir,s.file),'utf8'));
"""
        run = subprocess.run([node, "-e", program, str(tmp_path)], capture_output=True, text=True, timeout=30)
        assert run.returncode == 0, run.stderr


def test_existing_editorial_section_is_preserved_and_new_paints_are_linked():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is optional for offline JavaScript execution")
    program = """
const assert=require('node:assert/strict');
const AsyncFunction=Object.getPrototypeOf(async function(){}).constructor;
const styles=['Ink','Slate','Muted','Line','Paper'].map(name=>({
  name,id:'style-'+name,paints:[{type:'SOLID',color:{r:0,g:0,b:0}}]
}));
const page={id:'27:338',type:'PAGE',children:[{id:'existing',name:'Scientific Record — v2026.W48 Overview'}]};
const calls=[];
function node(id, fills, strokes, children=[]){
  return {id,fills,strokes,children,
    async setFillStyleIdAsync(s){calls.push([id,'fill',s])},
    async setStrokeStyleIdAsync(s){calls.push([id,'stroke',s])}};
}
const paint=(rgb,opacity=1,visible=true)=>({type:'SOLID',color:{r:rgb[0]/255,g:rgb[1]/255,b:rgb[2]/255},opacity,visible});
const leaf=node('leaf',[paint([154,52,18],.35)],[paint([220,38,38])]);
const root=node('root',[paint([245,244,239])],[],[leaf]);
const hidden=node('hidden',[paint([255,255,255],1,false)],[]);
const known=new Map([['27:338',page],['root',root],['leaf',leaf],['hidden',hidden]]);
const figma={
  async getNodeByIdAsync(id){return known.get(id)},
  async setCurrentPageAsync(){}, async getLocalPaintStylesAsync(){return styles},
  async loadFontAsync(){}, createSection(){throw Error('must not create a duplicate section')}
};
const source=JSON.parse(require('fs').readFileSync(0,'utf8'));
const body=source+String.raw`
let guarded=false;
try { createEditorialSection("Scientific Record - v2026.W48 Overview",0,0,100); }
catch(e) { guarded=e.message.includes("already exists"); }
track(await figma.getNodeByIdAsync("root"));
track(await figma.getNodeByIdAsync("hidden"));
const count=await linkCreatedPaintStyles();
return {guarded,count};
`;
(async()=>{
  const result=await new AsyncFunction('figma',body)(figma);
  assert.deepEqual(result,{guarded:true,count:4});
  assert.deepEqual(hidden.fills,[]);
  assert.deepEqual(calls.sort(),[
    ['leaf','fill','style-Line'],['leaf','stroke','style-Slate'],['root','fill','style-Paper']
  ]);
  assert.equal(page.children.length,1);
  const missing={...figma,getLocalPaintStylesAsync:async()=>styles.slice(0,4)};
  await assert.rejects(new AsyncFunction('figma',source)(missing),/Missing or invalid local palette style/);
})().catch(err=>{console.error(err);process.exit(1)});
"""
    run = subprocess.run(
        [node, "-e", program], input=json.dumps(JS_PREAMBLE),
        text=True, capture_output=True, timeout=30,
    )
    assert run.returncode == 0, run.stderr


def test_specimen_batch_has_duplicate_guard():
    code = (SYNC / "02b_specimens_batch1.js").read_text(encoding="utf-8")
    assert 'existingCards.has(name)' in code
    assert 'skipped: skippedSpecimens' in code
