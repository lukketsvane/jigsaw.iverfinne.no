"""Train a shape autoencoder and produce glyph-driven, shared-edge puzzle prototypes.

The model learns binary silhouettes, not history, identity, or chronology.
Archived mode selects actual source shapes; latent mode proposes new shapes.
Both are research-only: topology validation is not a manufacturing certificate.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from heller_jigsaw.data.corpus import MotifAsset, compute_sdf_from_mask
from heller_jigsaw.scale750.packer_gpu import pack_motifs_gpu, partition_gpu_750
from heller_jigsaw.geometry.export import write_cut_svg, write_outline_svg, write_pieces_svg
from heller_jigsaw.geometry.validate import ValidationConfig, validate_partition, _parse_cut_svg_paths, _parse_pieces_svg_polygons
from heller_jigsaw.geometry.outline import from_svg, SNAP
from heller_jigsaw.production.audit import measure
from shapely.ops import polygonize, unary_union
from shapely import set_precision
from shapely.strtree import STRtree
from heller_jigsaw.scale750.lock_repair import repair_necks_and_tips, clean_micro_segments

DISPLAY = ROOT / "helleristninger/figma_assets/display_glyphs"
SEEDS = ["hr_2807a9ef937b_011", "hr_c71c550ba977_007"]
SIZE = 48
LATENT = 32
TOKEN = re.compile(r"[MLZ]|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
cv2.setNumThreads(1)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, data):
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def normalize(mask, size=SIZE, span=None):
    ys, xs = np.where(mask > 0)
    if not len(xs):
        raise ValueError("Empty source silhouette")
    crop = mask[ys.min():ys.max()+1, xs.min():xs.max()+1].astype(np.uint8)
    span = span or size - 6
    h, w = crop.shape
    scale = span / max(h, w)
    bw, bh = max(1, round(w*scale)), max(1, round(h*scale))
    result = np.zeros((size,size), np.uint8)
    small = cv2.resize(crop,(bw,bh),interpolation=cv2.INTER_NEAREST)
    x,y = (size-bw)//2,(size-bh)//2
    result[y:y+bh,x:x+bw] = small
    return result


def parse_path(d):
    tokens = TOKEN.findall(d)
    if TOKEN.sub("",d).strip(" ,\n\r\t"):
        raise ValueError("Unsupported SVG command")
    paths=[]; current=[]; i=0
    while i<len(tokens):
        cmd=tokens[i]; i+=1
        if cmd in ("M","L"):
            if i+1>=len(tokens) or (cmd=="M" and current) or (cmd=="L" and not current):
                raise ValueError("Unexpected SVG path structure")
            current.append((float(tokens[i]),float(tokens[i+1]))); i+=2
        elif cmd=="Z":
            if len(current)<3:raise ValueError("Degenerate subpath")
            paths.append(np.asarray(current,np.float64));current=[]
        else:raise ValueError("Unexpected path token")
    if current or not paths:raise ValueError("Open or empty SVG")
    return paths


def rasterize(path, fill_rule, size=256):
    root=ET.parse(path).getroot()
    if any("transform" in e.attrib for e in root.iter()):
        raise ValueError("Unexpected source transform")
    elements=[e for e in root.iter() if e.tag.split("}")[-1]=="path"]
    if len(elements)!=1:raise ValueError("Expected one source vector path")
    contours=parse_path(elements[0].attrib["d"])
    p=np.concatenate(contours)
    lo,hi=p.min(0),p.max(0)
    scale=(size-16)/max(hi-lo)
    polys=[np.rint((c-(lo+hi)/2)*scale+(size-1)/2).astype(np.int32) for c in contours]
    if fill_rule=="evenodd":
        mask=np.zeros((size,size),np.uint8);cv2.fillPoly(mask,polys,1)
    elif fill_rule=="nonzero":
        winding=np.zeros((size,size),np.int16)
        for c in polys:
            m=np.zeros((size,size),np.uint8);cv2.fillPoly(m,[c],1)
            winding += m if cv2.contourArea(c,oriented=True)>=0 else -m.astype(np.int16)
        mask=(winding!=0).astype(np.uint8)
    else:raise ValueError(f"Unknown fill rule: {fill_rule}")
    if not mask.any():raise ValueError("Empty raster")
    return mask


def read_corpus():
    manifest=DISPLAY/"manifest.csv"
    with manifest.open(encoding="utf-8-sig",newline="") as f:
        inventory=list(csv.DictReader(f))
    if len({r["figure_id"] for r in inventory})!=len(inventory):
        raise ValueError("Duplicate figure identity in manifest")
    rows=[]; masks=[]; small=[]; exclusions=[]
    for r in inventory:
        if r["qa_status"]!="included":
            exclusions.append({"figure_id":r["figure_id"],"reason":r["qa_status"]});continue
        p=DISPLAY/r["svg"]
        if not p.resolve().is_relative_to(DISPLAY.resolve()) or digest(p)!=r["sha256"]:
            raise ValueError(f"Source asset verification failed: {p}")
        try:
            m=rasterize(p,r["fill_rule"]);s=normalize(m)
            if not s.any():raise ValueError("Empty normalized glyph")
        except ValueError as exc:
            exclusions.append({"figure_id":r["figure_id"],"reason":str(exc)});continue
        rows.append(r); masks.append(m);small.append(s)
    if not set(SEEDS)<={r["figure_id"] for r in rows}:
        raise ValueError("Reference glyphs missing from accepted source inventory")
    return rows,np.stack(masks),np.stack(small),exclusions,digest(manifest)


def split_groups(rows,masks,seed):
    # Keep source-document and exact/mirrored normalized-mask groups together.
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):parent[find(a)]=find(b)
    seen={}
    for i,(r,m) in enumerate(zip(rows,masks)):
        # A missing source ID never becomes a universal grouping key.
        keys=[("source",r["source_id"] or r["figure_id"]),
              ("shape",min(hashlib.sha256(m.tobytes()).hexdigest(),hashlib.sha256(m[:,::-1].tobytes()).hexdigest()))]
        for k in keys:
            if k in seen:union(i,seen[k])
            else:seen[k]=i
    groups={}
    for i in range(len(rows)):groups.setdefault(find(i),[]).append(i)
    rng=np.random.default_rng(seed)
    gs=list(groups.values());rng.shuffle(gs)
    valid=[];train=[]
    target=.18*len(rows)
    for g in gs:
        if len(valid)<target:valid.extend(g)
        else:train.extend(g)
    if not train or not valid:raise ValueError("Cannot split corpus into independent groups")
    return np.asarray(train),np.asarray(valid),len(groups)


class ShapeNet(nn.Module):
    def __init__(self):
        super().__init__()
        n=SIZE*SIZE
        self.encoder=nn.Sequential(nn.Linear(n,384),nn.LayerNorm(384),nn.GELU(),
                                   nn.Linear(384,128),nn.GELU(),nn.Linear(128,LATENT))
        self.decoder=nn.Sequential(nn.Linear(LATENT,128),nn.GELU(),nn.Linear(128,384),
                                   nn.GELU(),nn.Linear(384,n))
    def encode(self,x):return self.encoder(x.flatten(1))
    def decode(self,z):return self.decoder(z).reshape(-1,SIZE,SIZE)
    def forward(self,x):return self.decode(self.encode(x))


def objective(logits,target):
    prob=logits.sigmoid()
    # Foreground-balanced BCE + overlap loss. A blank output is not rewarded.
    bce=F.binary_cross_entropy_with_logits(logits,target,reduction="none")
    loss=(bce*(1+3*target)).mean()
    overlap=2*(prob*target).sum((1,2))/(prob.sum((1,2))+target.sum((1,2))+1e-6)
    return loss+(1-overlap).mean()


@torch.no_grad()
def evaluate(model,x):
    model.eval();scores=[]
    for b in x.split(128):
        a=model(b).sigmoid()>=.5;t=b>.5
        scores.extend(((a&t).sum((1,2))/(a|t).sum((1,2)).clamp_min(1)).cpu().tolist())
    return {"mean_iou":float(np.mean(scores)),"median_iou":float(np.median(scores)),
            "p10_iou":float(np.percentile(scores,10)),"examples":len(scores)}


def train(out,epochs,seed):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    rows,masks,small,exclusions,source_hash=read_corpus()
    train_idx,val_idx,group_count=split_groups(rows,small,seed)
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if dev.type=="cpu":torch.set_num_threads(min(6,torch.get_num_threads()))
    model=ShapeNet().to(dev);opt=torch.optim.AdamW(model.parameters(),lr=.0015)
    x=torch.from_numpy(small.astype(np.float32)).to(dev)
    tr=x[torch.as_tensor(train_idx,device=dev)];va=x[torch.as_tensor(val_idx,device=dev)]
    best=-1;history=[];best_state=None
    print(f"Training {len(rows)} shapes, {len(train_idx)} train / {len(val_idx)} held-out, {group_count} groups on {dev}",flush=True)
    for ep in range(epochs):
        model.train();losses=[]
        for idx in torch.randperm(len(tr),device=dev).split(128):
            y=tr[idx];noise=(torch.rand_like(y)<.025).float()
            inp=(y+noise).remainder(2)
            opt.zero_grad(set_to_none=True);loss=objective(model(inp),y)
            loss.backward();opt.step();losses.append(float(loss.detach()))
        val=evaluate(model,va);history.append({"epoch":ep+1,"loss":float(np.mean(losses)),**val})
        if val["mean_iou"]>best:
            best=val["mean_iou"];best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print(f"Epoch {ep+1}/{epochs}: held-out IoU {val['mean_iou']:.3f}",flush=True)
    model.load_state_dict(best_state);model.eval()
    with torch.no_grad():
        latents=torch.cat([model.encode(b).cpu() for b in x.split(128)]).numpy()
    torch.save({"state_dict":best_state,"size":SIZE,"latent":LATENT,"source_manifest_sha256":source_hash},out/"shape-net.pt")
    np.savez_compressed(out/"corpus.npz",masks=masks,small=small,latent=latents)
    dump(out/"sources.json",rows)
    report={"device":str(dev),"gpu":torch.cuda.get_device_name(0) if dev.type=="cuda" else None,
            "source_manifest_sha256":source_hash,"accepted":len(rows),"excluded":exclusions,
            "train_count":len(train_idx),"validation_count":len(val_idx),"source_or_exact_mask_groups":group_count,
            "train_ids":[rows[i]["figure_id"] for i in train_idx],
            "validation_ids":[rows[i]["figure_id"] for i in val_idx],
            "heldout":evaluate(model,va),"history":history,
            "license_status":"Private research only; mixed source rights, including non-commercial material."}
    dump(out/"training-report.json",report)
    # Show actual held-out masks above the learned reconstructions.
    sample=val_idx[:32];canvas=Image.new("L",(16*90,4*90),255)
    with torch.no_grad():pred=model(x[torch.as_tensor(sample,device=dev)]).sigmoid().cpu().numpy()>=.5
    for k,i in enumerate(sample):
        col=k%16;row=(k//16)*2
        for j,a in enumerate((small[i],pred[k])):
            m=Image.fromarray((a.astype(np.uint8)*255)).resize((84,84),Image.Resampling.NEAREST)
            canvas.paste(0,(col*90,row*90+j*90,col*90+84,row*90+j*90+84),m)
    canvas.save(out/"heldout-reconstruction.png")
    print("TRAINED",out,report["heldout"],flush=True)


def load_model(run):
    rows=json.loads((run/"sources.json").read_text(encoding="utf-8"))
    ckpt=torch.load(run/"shape-net.pt",map_location="cpu",weights_only=True)
    if ckpt["source_manifest_sha256"]!=digest(DISPLAY/"manifest.csv"):
        raise ValueError("Model source manifest differs from current source files; retrain explicitly")
    model=ShapeNet();model.load_state_dict(ckpt["state_dict"]);model.eval()
    data=np.load(run/"corpus.npz",allow_pickle=False)
    return model,rows,data["masks"],data["small"],data["latent"]


def shape_core(mask):
    # Continuous, hole-free target for common-line cutting. Preserve full
    # unaltered source raster separately; these are distinct representations.
    labels,n=ndimage.label(mask>0,structure=np.ones((3,3),int))
    if n<1:raise ValueError("Empty shape proposal")
    counts=np.bincount(labels.ravel());counts[0]=0
    keep=labels==counts.argmax()
    core=ndimage.binary_fill_holes(keep)
    retention=keep.sum()/max(1,np.count_nonzero(mask))
    if retention<.78 or core.mean()<.018:raise ValueError("Fragmented or negligible shape proposal")
    return normalize(core.astype(np.uint8),256,224).astype(np.float32),float(retention)


def make_motif(row,mask):
    core,retention=shape_core(mask)
    return MotifAsset(asset_id=row["figure_id"],family=row.get("category","unclassified"),
        motif_class=row.get("motif_class","unclassified"),mask=core,
        sdf=compute_sdf_from_mask(core),site=row.get("site",""),
        source_group=row.get("source_id",""),source_url=row.get("source_url",""),
        license=row.get("licence",""),commercial_ok=False,
        jigsaw_tier="neural_prototype",metrics={"source_ink_retention":retention})


def select(model,rows,masks,small,latent,seeds,count,seed,mode):
    idx={r["figure_id"]:i for i,r in enumerate(rows)}
    if not seeds or len(set(seeds))!=len(seeds) or set(seeds)-idx.keys() or count<len(seeds):
        raise ValueError("Invalid seed IDs or piece count")
    ss=[idx[f] for f in seeds];rng=np.random.default_rng(seed)
    # Whitening prevents a high-amplitude latent coordinate dominating search.
    z=(latent-latent.mean(0))/np.maximum(latent.std(0),.05)
    chosen=[];used=set();docs=set()
    def add(i):
        if i in used:return False
        try:m=make_motif(rows[i],masks[i])
        except ValueError:return False
        used.add(i);docs.add(rows[i]["source_id"])
        chosen.append((m,dict(rows[i],kind="archival",nearest_seed=None),masks[i]));return True
    for i in ss:
        if not add(i):raise ValueError(f"Seed has no suitable continuous cut core: {rows[i]['figure_id']}")
    # Use the learned latent space together with an explicit pose-sensitive
    # comparison. Restrict neighbors to the human-labelled collection, unless
    # the user deliberately selected an unclassified reference.
    smooth=np.stack([cv2.GaussianBlur(m.astype(np.float32),(0,0),1.6).ravel() for m in small])
    norms=np.sum(smooth*smooth,axis=1)
    rankings=[]
    for i in ss:
        distance=np.linalg.norm(z-z[i],axis=1)
        pose=1-2*(smooth@smooth[i])/(norms+norms[i]+1e-6)
        score=.42*distance/max(float(np.median(distance)),1e-6)+.58*pose
        rankings.append(np.argsort(score))
    if mode=="archive":
        while len(chosen)<count:
            changed=False
            for j,ranking in enumerate(rankings):
                if len(chosen)>=count:break
                for i in ranking:
                    i=int(i);r=rows[i]
                    if i in used or r["category"]!="human" or r["source_id"] in docs:continue
                    if add(i):
                        chosen[-1][1]["nearest_seed"]=seeds[j]
                        chosen[-1][1]["embedding_distance"]=float(np.linalg.norm(z[i]-z[ss[j]]))
                        changed=True;break
            if not changed:raise RuntimeError("Insufficient distinct-source usable motifs")
    else:
        # Reference-conditioned generation: apply the learned change in
        # decoded logits as a bounded displacement to the original SDF.
        # Unlike a free 48px decoder mask, this retains source details.
        std=np.maximum(latent.std(0),.01)
        def topology(m):
            return (ndimage.label(m>0)[1],ndimage.label(ndimage.binary_fill_holes(m>0)&~(m>0))[1])
        seen={hashlib.sha256(q[2].tobytes()).hexdigest() for q in chosen}
        tries=0
        while len(chosen)<count and tries<count*200:
            j=(len(chosen)-len(ss))%len(ss);i=ss[j]
            neighbors=[int(k) for k in rankings[j] if int(k)!=i and rows[int(k)]["category"]=="human"][:24]
            k=neighbors[int(rng.integers(len(neighbors)))];tries+=1
            mix=float(rng.uniform(.20,.65));v=(1-mix)*latent[i]+mix*latent[k]+rng.normal(0,.12,size=LATENT)*std
            with torch.no_grad():
                delta=(model.decode(torch.from_numpy(v.astype(np.float32))[None])-
                       model.decode(torch.from_numpy(latent[i].astype(np.float32))[None])).numpy()[0]
            base=normalize(masks[i],256,224)
            # The 48px model's normalized source occupies 42 pixels. Map the
            # same normalized coordinates into the 256px canvas.
            field=cv2.resize(delta,(256,256),interpolation=cv2.INTER_CUBIC)
            field=np.clip(field,-1.6,1.6)
            signed=compute_sdf_from_mask(base.astype(np.float32))
            strength=float(rng.uniform(1.5,4.2))
            mask=(signed-field*strength<0).astype(np.uint8)
            if mask.mean()<.02 or mask.mean()>.68 or mask[[0,-1]].any() or mask[:,[0,-1]].any():continue
            overlap=float(np.logical_and(mask,base).sum()/max(np.logical_or(mask,base).sum(),1))
            if not .82<=overlap<=.985 or topology(mask)!=topology(base):continue
            key=hashlib.sha256(mask.tobytes()).hexdigest()
            if key in seen:continue
            r={"figure_id":f"neural-{seed}-{len(chosen)+1:03d}","category":"unclassified",
               "motif_class":"learned_shape_proposal","licence":"Mixed-rights training sources; research only",
               "source_id":rows[i]["source_id"],"source_url":rows[i]["source_url"],
               "kind":"generated","nearest_seed":seeds[j],"latent_neighbor":rows[k]["figure_id"],
               "source_shape_iou":overlap,"generation":"bounded learned SDF displacement"}
            try:motif=make_motif(r,mask)
            except ValueError:continue
            seen.add(key);chosen.append((motif,r,mask))
        if len(chosen)!=count:raise RuntimeError("Insufficient viable neural proposals")
    return chosen


def render_targets(chosen,out):
    cols=min(8,len(chosen));cell=180
    im=Image.new("L",(cols*cell,math.ceil(len(chosen)/cols)*cell),255)
    for i,(_,r,mask) in enumerate(chosen):
        m=Image.fromarray(normalize(mask,cell-12,cell-24)*255)
        x=i%cols*cell+6;y=i//cols*cell+6
        im.paste(0,(x,y,x+m.width,y+m.height),m)
    im.save(out/"motif-targets.png")


def render_board(part,targets,out):
    xmin,ymin,xmax,ymax=part.outline.bounds
    scale=min(1800/(xmax-xmin),1600/(ymax-ymin));pad=32
    W,H=math.ceil((xmax-xmin)*scale)+2*pad,math.ceil((ymax-ymin)*scale)+2*pad
    def pts(coords):return [(round(pad+(x-xmin)*scale),round(pad+(y-ymin)*scale)) for x,y in coords]
    image=Image.new("L",(W,H),255);d=ImageDraw.Draw(image)
    for f in part.faces:d.polygon(pts(f.polygon.exterior.coords),fill=0)
    # White common seams show piece shape clearly. No fictitious engraving.
    for edge in part.edges:
        if edge.is_interior:d.line(pts(edge.coords),fill=255,width=3,joint="curve")
    image.save(out/"puzzle-preview.png")
    target=Image.new("L",(W,H),255);d=ImageDraw.Draw(target)
    for f in part.faces:d.line(pts(f.polygon.exterior.coords),fill=135,width=2,joint="curve")
    for p in targets:
        d.polygon(pts(p.exterior.coords),fill=0)
    target.save(out/"targets-over-seams.png")



def audit_export(out, expected):
    """Independent common-line SVG round-trip plus thin-tip measurements."""
    outline=from_svg(out/"outline.svg")
    lines,meta=_parse_cut_svg_paths(out/"REVIEW-ONLY-common-line-cut.svg")
    duplicates=[];tree=STRtree(lines)
    for i,line in enumerate(lines):
        for j in tree.query(line):
            j=int(j)
            if j>i and line.intersection(lines[j]).length>.01:
                duplicates.append([i,j])
    faces=[p for p in polygonize(unary_union([set_precision(l,grid_size=SNAP) for l in lines]))
           if p.is_valid and p.area>1e-4 and outline.contains(p.representative_point())]
    closed=_parse_pieces_svg_polygons(out/"closed-pieces.svg")
    coverage=unary_union(faces).symmetric_difference(outline).area/outline.area if faces else None
    correspondence=max(min(p.symmetric_difference(q).area/p.area for q in faces) for p in closed) if len(faces)==len(closed)==expected else None
    tips=[]
    for i,p in enumerate(closed):
        try:value=float(measure(p,kerf=.25,r=1.5)["max_tip_loss_mm"])
        except (ValueError,ArithmeticError):value=None
        tips.append({"piece":i+1,"max_tip_loss_mm":value})
    gates={"svg_mm_units":bool(meta["units_mm"]),
           "svg_no_fills_or_labels":meta["text_elements"]==0 and meta["filled_paths"]==0,
           "svg_no_duplicate_cuts":not duplicates,
           "svg_reimport_piece_count":len(faces)==len(closed)==expected,
           "svg_reimport_coverage":coverage is not None and coverage<=.001,
           "svg_closed_piece_correspondence":correspondence is not None and correspondence<=.001,
           "tip_loss_at_025mm_kerf":len(tips)==expected and all(t["max_tip_loss_mm"] is not None and t["max_tip_loss_mm"]<=6.0 for t in tips)}
    result={"gates":gates,"all_passed":all(gates.values()),"reimported_faces":len(faces),
            "coverage_rel_error":coverage,"max_correspondence_rel_error":correspondence,
            "duplicate_cut_pairs":duplicates,"thin_tip_measurements":tips}
    dump(out/"svg-audit.json",result)
    return result

def build(run,out,count,seeds,seed,mode):
    if out.exists():raise FileExistsError(out)
    model,rows,masks,small,latent=load_model(run)
    chosen=select(model,rows,masks,small,latent,seeds,count,seed,mode)
    out.mkdir(parents=True)
    render_targets(chosen,out)
    motifs=[q[0] for q in chosen];records=[q[1] for q in chosen]
    dump(out/"piece-provenance.json",records)
    print("Selected",len(motifs),"motifs, beginning shared-edge solver",flush=True)
    log=lambda s:print(s,flush=True)
    board_w=math.sqrt(count)*56
    layout=pack_motifs_gpu(motifs,board_width_mm=board_w,board_height_mm=board_w*.78,
                           seed=seed,restarts=1,relax_steps=35,log=log)
    part,targets=partition_gpu_750(layout,motifs,records,px=.35,bay=12,closing_mm=3.0,log=log)
    if part.num_pieces!=count:raise RuntimeError("Piece-count mismatch")
    cfg=ValidationConfig(kerf_mm=.15,min_neck_mm=3.0,min_segment_mm=.05)
    pre=validate_partition(part,expected_n=count,config=cfg)
    dump(out/"quality-before-repair.json",pre)
    part,repairs=repair_necks_and_tips(part,targets,min_neck_mm=3.0,max_tip_mm=6.0,max_passes=3,log=log)
    part=clean_micro_segments(part,min_seg_mm=.05,log=log)
    quality=validate_partition(part,expected_n=count,config=cfg)
    dump(out/"repair-log.json",repairs)
    fidelities=[]
    for f,t in zip(part.faces,targets):
        fidelities.append(float(f.polygon.intersection(t).area/max(f.polygon.union(t).area,1e-9)))
    dump(out/"partition.json",part.to_dict());dump(out/"quality.json",quality)
    write_outline_svg(part.outline,out/"outline.svg")
    # Name makes the unapproved status visible even outside the folder.
    write_cut_svg(part,out/"REVIEW-ONLY-common-line-cut.svg")
    write_pieces_svg(part,out/"closed-pieces.svg")
    render_board(part,targets,out)
    svg_review=audit_export(out,count)
    summary={"mode":mode,"seed":seed,"reference_ids":seeds,"piece_count":part.num_pieces,
             "model_sha256":digest(run/"shape-net.pt"),"all_geometry_gates_passed":quality["all_hard_gates_passed"],
             "gates":quality["gates"],"summary":quality["summary"],
             "svg_and_tip_gates":svg_review["gates"],
             "all_preflight_gates_passed":quality["all_hard_gates_passed"] and svg_review["all_passed"],
             "mean_filled_core_iou":float(np.mean(fidelities)),"per_piece_filled_core_iou":fidelities,
             "packing":layout.metrics,"production_approved":False,
             "limitations":["Neural selection/proposals and deterministic geometric partition are separate.",
                            "Internal holes and disconnected details are not cut as separate pieces; core geometry can differ from display glyph.",
                            "Solver may rotate targets to fit. Source orientation is retained in motif-targets.png.",
                            "No independent physical fabrication approval, full motion verification, or rights clearance.",
                            "Guyana seed is a non-Nordic source. No historical inference or date assignment."]}
    dump(out/"prototype-report.json",summary)
    print("BUILT",out,"pieces",count,"mean core IoU",summary["mean_filled_core_iou"],"gates",quality["gates"],flush=True)
    return 0 if summary["all_preflight_gates_passed"] else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train");t.add_argument("--out",type=Path,required=True);t.add_argument("--epochs",type=int,default=24);t.add_argument("--seed",type=int,default=42)
    b=sub.add_parser("build");b.add_argument("--model",type=Path,required=True);b.add_argument("--out",type=Path,required=True)
    b.add_argument("--pieces",type=int,default=16);b.add_argument("--seed",type=int,default=42)
    b.add_argument("--reference",action="append");b.add_argument("--mode",choices=("archive","latent"),default="archive")
    args=p.parse_args()
    if args.command=="train":
        if args.epochs<1:p.error("epochs must be positive")
        train(args.out,args.epochs,args.seed)
    else:
        if not 2<=args.pieces<=100:p.error("choose 2–100 pieces for this prototype")
        return build(args.model,args.out,args.pieces,args.reference or SEEDS,args.seed,args.mode)
    return 0

if __name__=="__main__":raise SystemExit(main())
