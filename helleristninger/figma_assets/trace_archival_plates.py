from pathlib import Path
from collections import Counter
import argparse,hashlib,json,math,re,runpy
import cv2
cv2.setNumThreads(1)
import numpy as np
from skimage.measure import find_contours
from PIL import Image,ImageDraw,ImageFont
from helleristninger.figma_assets import curate_figma_collection as c
parser=argparse.ArgumentParser()
parser.add_argument("--sources",type=Path,required=True)
parser.add_argument("--output",type=Path,required=True)
parser.add_argument("--prior-manifest",type=Path,action="append",default=[])
args=parser.parse_args()
repo=Path(__file__).resolve().parents[2]
base=repo/"helleristninger"
out=args.output.resolve()
if out.exists():
 raise FileExistsError(out)
for p in ("display_svg","source_svg","preview/svg"):
 (out/p).mkdir(parents=True,exist_ok=True)
source_rows=json.loads(args.sources.read_text(encoding="utf-8"))
sources={r["review_number"]:r for r in source_rows}
if len(sources)!=len(source_rows):
 raise ValueError("Duplicate review_number")
selected=sorted(sources)
prior=[]
for manifest in args.prior_manifest or [base/'figma_assets/wave5_reviewed/manifest.json']:
 prior.extend(json.loads(manifest.read_text(encoding='utf-8'))['assets'])
hashes=[]
catalog=json.loads((base/'jigsaw_corpus/processed/catalog.json').read_text(encoding='utf-8'))
for r in catalog:
 p=base/'jigsaw_corpus'/str(r.get('mask_path') or '')
 if p.is_file():
  with Image.open(p) as im:hashes.extend(c.compute_phash64_pair(np.array(im.convert('L'))))
for f in (base/'figma_assets').glob('curated_wave_*.json'):
 for a in json.loads(f.read_text(encoding='utf-8'))['assets']:
  hashes.extend(int(a[k],16) for k in ('shape_phash','shape_phash_mirror') if a.get(k))
for a in prior:hashes.extend(int(a[k],16) for k in ('shape_phash','shape_phash_mirror'))
pool=np.array(sorted(set(hashes)),dtype=np.uint64)
renderer=runpy.run_path(str(repo/'scripts/export_helleristninger_gif_frames.py'))['render']
stats=Counter();assets=[];processed_sources=[]
def overlap(a,b):
 ax,ay,aw,ah=a;bx,by,bw,bh=b
 return max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
def merge(a,b):
 x=min(a[0],b[0]);y=min(a[1],b[1]);return x,y,max(a[0]+a[2],b[0]+b[2])-x,max(a[1]+a[3],b[1]+b[3])-y
def norm(mask,span=232):
 p=cv2.findNonZero((mask>127).astype(np.uint8))
 if p is None:return np.zeros((256,256),bool)
 x,y,w,h=cv2.boundingRect(p);scale=span/max(w,h)
 v=cv2.resize(mask[y:y+h,x:x+w].astype(np.uint8),(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)>127
 z=np.zeros((256,256),bool);hh,ww=v.shape;z[(256-hh)//2:(256-hh)//2+hh,(256-ww)//2:(256-ww)//2+ww]=v
 return z
def paths(mask,eps,scale):
    up=2
    grid=np.pad(np.repeat(np.repeat(mask>0,up,axis=0),up,axis=1),1)
    contours=find_contours(grid,0.5,fully_connected='high')
    strings=[];nv=0;polys=[]
    for contour in contours:
        xy=(contour[:,::-1]-0.5)/up
        xy=xy.astype(np.float32).reshape(-1,1,2)
        if cv2.contourArea(xy)<1.0:continue
        q=cv2.approxPolyDP(xy,eps,True)
        if len(q)<3:continue
        xy=q.reshape(-1,2);nv+=len(xy)
        strings.append('M '+' L '.join(f'{max(0,x*scale):.3f} {max(0,y*scale):.3f}' for x,y in xy)+' Z')
        polys.append(np.rint(xy*4-0.5).astype(np.int32))
    ras=np.zeros((mask.shape[0]*4,mask.shape[1]*4),np.uint8)
    if polys:cv2.fillPoly(ras,polys,255)
    ras=(cv2.resize(ras,(mask.shape[1],mask.shape[0]),interpolation=cv2.INTER_AREA)>127).astype(np.uint8)*255
    return ' '.join(strings),nv,ras
for idx in selected:
 r=sources[idx];p=base/r['raw_path']
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:stats['hash_fail']+=1;continue
 with Image.open(p) as im:
  gray=np.array(im.convert('L'))
 ih,iw=gray.shape
 if min(iw,ih)<60:stats['too_small_source']+=1;continue
 _,mask=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
 if np.count_nonzero(mask)>mask.size*.38:stats['dark_background_or_shading']+=1;continue
 n,labels,cc,_=cv2.connectedComponentsWithStats(mask)
 boxes=[]
 for x,y,w,h,area in cc[1:]:
  if area<max(8,iw*ih*.000045) or max(w,h)<min(iw,ih)*.055 or min(w,h)<max(5,min(iw,ih)*.018):continue
  if w>iw*.99 and h>ih*.99:continue
  if max(w,h)/max(1,min(w,h))>12:continue
  boxes.append(tuple(map(int,(x,y,w,h))))
 merged=True
 while merged:
  merged=False
  for i,a in enumerate(boxes):
   for j in range(i+1,len(boxes)):
    b=boxes[j]
    if overlap(a,b)/max(1,min(a[2]*a[3],b[2]*b[3]))>=.12:
     boxes[i]=merge(a,b);boxes.pop(j);merged=True;break
   if merged:break
 boxes=sorted(boxes,key=lambda b:(b[1],b[0]))
 count_before=len(assets)
 for x,y,w,h in boxes:
  margin=max(3,round(max(w,h)*.025))
  x0=max(0,x-margin);y0=max(0,y-margin);x1=min(iw,x+w+margin);y1=min(ih,y+h+margin)
  raw=gray[y0:y1,x0:x1]
  if min(raw.shape)<9:continue
  _,ma=cv2.threshold(raw,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
  block=min(151,max(15,(min(raw.shape)//2)|1))
  if block>=min(raw.shape):block=((min(raw.shape)-1)//2)*2+1
  if block<3:continue
  mb=cv2.adaptiveThreshold(raw,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,block,11)
  cn,ll,st,_=cv2.connectedComponentsWithStats(ma);keep=np.zeros(cn,np.uint8);keep[1:]=np.where(st[1:,4]>=3,255,0);ma=keep[ll]
  agr=np.count_nonzero((ma>0)&(mb>0))/max(1,np.count_nonzero((ma>0)|(mb>0)))
  if agr<.73:stats['threshold_agreement_low']+=1;continue
  if np.count_nonzero(ma[[0,-1],:])+np.count_nonzero(ma[:,[0,-1]])>0:stats['clipped_or_adjacent_ink']+=1;continue
  pts=cv2.findNonZero(ma)
  if pts is None:continue
  xx,yy,ww,hh=cv2.boundingRect(pts)
  ma=ma[yy:yy+hh,xx:xx+ww];x0+=xx;y0+=yy
  if min(ww,hh)<8 or max(ww,hh)<24 or ww*hh>2000000:continue
  fill=np.count_nonzero(ma)/ma.size
  if fill<.025 or fill>.88:stats['fill_outside_range']+=1;continue
  scale=80/max(ww,hh);W=ww*scale;H=hh*scale
  if min(W,H)<5:continue
  best=None
  for e in (.16,.10,.055,.025,0.0):
   d,nv,ras=paths(ma,max(.0,e/scale),scale)
   if not d or nv>1800:continue
   fid=np.count_nonzero((ma>0)&(ras>0))/max(1,np.count_nonzero((ma>0)|(ras>0)))
   if fid>=.965:
    best=d,nv,ras,fid,e;break
  if best is None:stats['vector_fidelity_low']+=1;continue
  d,nv,ras,fidelity,e=best
  normalized=norm(ma,204).astype(np.uint8)*255;h0,h1=c.compute_phash64_pair(normalized)
  if len(pool) and c._min_hamming_vec((h0,h1),pool)<=5:stats['near_duplicate']+=1;continue
  fid='hr_'+r['sha256'][:12]+'_cp_'+str(x0)+'_'+str(y0)
  if any(a['figure_id']==fid for a in assets):stats['duplicate_id']+=1;continue
  ds=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.4f}" height="{H:.4f}" viewBox="0 0 {W:.4f} {H:.4f}"><path fill="#111111" fill-rule="evenodd" d="{d}"/></svg>'
  renderer({'d':d,'fill_rule':'evenodd','figure_id':fid,'filename':f'{fid}.png','live_size':None},out/'preview',512,16,4,(17,17,17))
  with Image.open(out/'preview'/f'{fid}.png') as im:alpha=np.array(im.convert('RGBA'))[:,:,3]
  v=norm(ma);q=norm(alpha);ri=np.count_nonzero(v&q)/max(1,np.count_nonzero(v|q))
  if ri<.86:stats['render_iou_low']+=1;continue
  rawd,_,_=paths(ma,max(0,e/scale),1.0)
  rs=f'<svg xmlns="http://www.w3.org/2000/svg" width="{ww}" height="{hh}" viewBox="0 0 {ww} {hh}" data-figure-id="{fid}" data-scale-calibrated="false" data-units="px"><g id="figures"><path id="path_{fid}" fill="#111111" fill-rule="evenodd" d="{rawd}"/></g></svg>'
  (out/'display_svg'/f'{fid}.svg').write_text(ds,encoding='utf-8');(out/'source_svg'/f'{fid}.svg').write_text(rs,encoding='utf-8')
  a={'number':len(assets)+1,'figure_id':fid,'source_review_number':idx,'source_id':r['source_id'],'source_title':r.get('title'),'source_url':r.get('source_url'),'raw_path':r['raw_path'],'source_sha256':r['sha256'],'license':r.get('license') or r.get('licence'),'rights_holder':r.get('rights_holder') or r.get('creator'),'source_caption':r['caption_excerpt'],'reported_site':r.get('site'),'reported_country':r.get('country'),'geography_status':'unverified_manifest_geography; refer to original caption','crop_px':[x0,y0,ww,hh],'w':W,'h':H,'d':d,'svg':ds,'threshold_agreement_iou':round(agr,4),'vector_fidelity_iou':round(fidelity,4),'render_iou':round(ri,4),'shape_phash':f'{h0:016x}','shape_phash_mirror':f'{h1:016x}','method':'whole-crop subpixel marching squares on 2x binary grid; local Gaussian threshold crosscheck; rendered SVG overlap','status':'needs_visual_review'}
  assets.append(a);pool=np.append(pool,np.array([h0,h1],dtype=np.uint64))
 processed_sources.append({'index':idx,'source_id':r['source_id'],'candidates':len(assets)-count_before})
 if idx%10==0 or len(assets)-count_before>4:print('plate',idx,'proposals',len(boxes),'accepted',len(assets),flush=True)
 (out/'candidates.json').write_text(json.dumps(assets,ensure_ascii=False),encoding='utf-8')
 stats['plates_traced']+=1
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
for start in range(0,len(assets),30):
 batch=assets[start:start+30];sheet=Image.new('RGB',(1440,((len(batch)+5)//6)*208),'white');draw=ImageDraw.Draw(sheet)
 for j,a in enumerate(batch):
  x=j%6*240;y=j//6*208
  with Image.open(base/a['raw_path']) as im:
   xx,yy,ww,hh=a['crop_px'];crop=im.convert('RGB').crop((xx,yy,xx+ww,yy+hh));crop.thumbnail((112,174));sheet.paste(crop,(x+(116-crop.width)//2,y+(176-crop.height)//2))
  with Image.open(out/'preview'/f"{a['figure_id']}.png") as im:
   im=im.resize((120,120),Image.Resampling.LANCZOS);sheet.paste(im,(x+120,y+28),im)
  draw.text((x+5,y+181),f"{a['number']} | p{a['source_review_number']} | {a['render_iou']:.2f}",font=font,fill='black')
 sheet.save(out/f'qa_{start//30+1:02}.jpg',quality=90)
(out/'trace_report.json').write_text(json.dumps({'stats':dict(stats),'source_rows':processed_sources,'candidate_count':len(assets)},indent=2),encoding='utf-8')
print('RESULT',json.dumps({'candidate_count':len(assets),'stats':dict(stats),'sheets':(len(assets)+29)//30}),flush=True)
