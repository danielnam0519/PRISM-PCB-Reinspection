"""Generate seeded, layout-disjoint grayscale SMT inspection crops and COCO labels."""
import hashlib
import io
import json
from pathlib import Path
import zipfile
import concurrent.futures as futures
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "PRISM100K"
SIZE = 96
SEED = 122026
NAMES = ("normal","shifted","bridge")
SPLITS = {"train":100000,"val":5000,"test":5000}
PRIORS = np.random.default_rng(SEED).dirichlet([7.,3.,3.])

def integer(r, low, high):
    return int(r.integers(low, high+1))

def layout(group):
    r=np.random.default_rng(99003+group)
    board=Image.new("L",(SIZE,SIZE),integer(r,48,90)); draw=ImageDraw.Draw(board)
    base=board.getpixel((0,0))
    for _ in range(38):
        x,y=r.integers(-10,98,2); n,m=r.integers(3,18,2)
        draw.line([(x,y),(x+n,y),(x+n+m,y+m)],fill=int(np.clip(base+integer(r,-12,18),0,255)),width=integer(r,1,2))
    for _ in range(12):
        x,y=r.integers(0,SIZE,2)
        draw.ellipse((x-2,y-2,x+2,y+2),fill=base+26)
        draw.ellipse((x-1,y-1,x+1,y+1),fill=base-20)
    return board,integer(r,12,16),integer(r,6,8),integer(r,23,51),integer(r,115,163)

def render(design,r,label):
    board,w,pitch,body,pad=design
    img=board.copy(); d=ImageDraw.Draw(img)
    cx=48+integer(r,-7,7); cy=48+integer(r,-6,6)
    pins=[cy+int(round((i-2.5)*pitch)) for i in range(6)]
    top,bottom=pins[0]-4,pins[-1]+4
    d.rounded_rectangle((cx-w-12,top-4,cx+w+12,bottom+4),radius=3,outline=integer(r,138,190))
    for row in pins:
        for side in (-1,1):
            px=cx+side*(w+6)
            d.rectangle((px-5,row-2,px+5,row+2),fill=pad)
    dx,dy=integer(r,-1,1),integer(r,-1,1)
    if label==1:
        dx=integer(r,3,8)*r.choice([-1,1]);dy=integer(r,2,6)*r.choice([-1,1])
    bx,by=int(cx+dx),int(cy+dy)
    metal=integer(r,175,225)
    for row in pins:
        for side in (-1,1):
            px=bx+side*(w+3)
            d.rectangle((px-4,row+dy-1,px+4,row+dy+1),fill=metal)
            d.line((px-3,row+dy-1,px+3,row+dy-1),fill=min(250,metal+17))
    d.rounded_rectangle((bx-w,top+dy,bx+w,bottom+dy),radius=2,fill=body,outline=body+19)
    d.ellipse((bx-w+2,top+dy+2,bx-w+5,top+dy+5),fill=body+37)
    for j in range(integer(r,1,3)):
        start=bx-w+6; yy=by-4+j*3
        d.line((start,yy,start+integer(r,4,10),yy),fill=body+integer(r,6,16))
    box=None
    if label==1:
        box=(min(cx,bx)-w-10,min(top,top+dy),max(cx,bx)+w+11,max(bottom,bottom+dy)+1)
    if label==2:
        side=int(r.choice([-1,1])); i=integer(r,0,4); px=cx+side*(w+integer(r,4,8))
        a,b=pins[i],pins[i+1]; bend=integer(r,-2,2)
        d.line([(px,a),(px+bend,(a+b)//2),(px,b)],fill=metal-10,width=integer(r,3,5))
        d.line([(px-1,a),(px-1+bend,(a+b)//2),(px-1,b)],fill=metal+10,width=1)
        box=(px-4,a-2,px+5,b+3)
    turns=integer(r,0,3)
    if turns:
        img=img.transpose((Image.Transpose.ROTATE_90,Image.Transpose.ROTATE_180,Image.Transpose.ROTATE_270)[turns-1])
        for _ in range(turns):
            if box:
                x,y,x2,y2=box;box=(y,SIZE-x2,y2,SIZE-x)
    img=img.filter(ImageFilter.GaussianBlur(float(r.uniform(.1,.68))))
    arr=np.asarray(img).astype(np.float32)
    arr=arr*r.uniform(.86,1.12)+r.uniform(-7,8)+r.normal(0,r.uniform(1.2,4.5),arr.shape)
    return Image.fromarray(np.uint8(np.clip(arr,0,255))),box

def shard(params):
    split,part,start,n,offset=params
    name=f"PRISM_{split}_{part:02d}.zip"
    images=[];anns=[];counts=[0,0,0];last=None
    with zipfile.ZipFile(OUT/name,"w") as z:
        for i in range(start,start+n):
            uid=offset+i; group=uid//25
            if group!=last: design=layout(group);last=group
            r=np.random.default_rng(SEED+uid*97)
            label=int(r.choice(3,p=PRIORS));counts[label]+=1
            img,box=render(design,r,label)
            filename=hashlib.sha256(f"prism-2:{uid}".encode()).hexdigest()[:16]+".jpg"
            image_path=f"images/{filename}"; buf=io.BytesIO()
            img.save(buf,"JPEG",quality=integer(r,78,95));z.writestr(image_path,buf.getvalue())
            images.append(dict(id=uid,file_name=image_path,width=SIZE,height=SIZE,layout_id=group))
            if box:
                x,y,x2,y2=map(int,box);w=x2-x;h=y2-y
                anns.append(dict(id=uid,image_id=uid,category_id=label,bbox=[x,y,w,h],area=w*h,iscrowd=0))
        doc=dict(info={"description":"PRISM synthetic SMT inspection crops v2","split":split},images=images,annotations=anns,categories=[{"id":1,"name":"shifted"},{"id":2,"name":"bridge"}])
        z.writestr("annotations.json",json.dumps(doc,separators=(",",":")),compress_type=zipfile.ZIP_DEFLATED)
    return name,counts

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    jobs=[];off=0
    for s,n in SPLITS.items():
        for i,start in enumerate(range(0,n,20000)):
            jobs.append((s,i+1,start,min(n-start,20000),off))
        off+=n
    with futures.ProcessPoolExecutor(max_workers=5) as pool:
        parts=dict(pool.map(shard,jobs))
    (OUT/"manifest.json").write_text(json.dumps({"seed":SEED,"class_names":NAMES,"class_probabilities":PRIORS.tolist(),"parts":parts},indent=2))
    print(parts,flush=True)
if __name__=="__main__": main()
