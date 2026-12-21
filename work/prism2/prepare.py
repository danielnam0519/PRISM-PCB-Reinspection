from pathlib import Path
import io,json,zipfile,hashlib
import numpy as np
from detector import features,read_image,untranspose
from generate import OUT,SPLITS

CACHE=Path(__file__).resolve().parent/"cache"
def prepare():
    CACHE.mkdir(exist_ok=True)
    all_groups=set(); all_hashes=set()
    for split,n in SPLITS.items():
        arrays={}; cursor=0; group_set=set(); ids=set()
        def allocate(name,shape,dtype):
            arrays[name]=np.lib.format.open_memmap(CACHE/f"{split}_{name}.npy",mode="w+",dtype=dtype,shape=(n,*shape))
        for name,shape,typ in [("g",(1024,),"u1"),("p",(10,169),"u1"),("a",(11,4),"f4"),("t",(),"bool"),("y",(),"i1"),("box",(4,),"f4"),("uid",(),"i4")]:
            allocate(name,shape,typ)
        for part in sorted(OUT.glob(f"PRISM_{split}_*.zip")):
            with zipfile.ZipFile(part) as z:
                doc=json.loads(z.read("annotations.json"))
                ann={a["image_id"]:a for a in doc["annotations"]}
                assert len(ann)==len(doc["annotations"])
                for start in range(0,len(doc["images"]),64):
                    items=doc["images"][start:start+64]; ims=[]; ys=[]; boxes=[]
                    for im in items:
                        uid=im["id"]; assert uid not in ids;ids.add(uid); group_set.add(im["layout_id"])
                        raw=z.read(im["file_name"]);sha=hashlib.sha256(raw).digest()
                        assert sha not in all_hashes;all_hashes.add(sha)
                        ims.append(read_image(io.BytesIO(raw))); a=ann.pop(uid,None)
                        x,y,w,h=a["bbox"] if a else (0,0,0,0)
                        if a: assert a["category_id"] in (1,2) and 0<=x<x+w<=96 and 0<=y<y+h<=96
                        ys.append(a["category_id"] if a else 0);boxes.append([x,y,x+w,y+h])
                    g,p,anchors,t=features(np.stack(ims));end=cursor+len(ims)
                    for k,v in zip(("g","p","a","t","y","box","uid"),(g,p,anchors,t,ys,boxes,[i["id"] for i in items])):
                        arrays[k][cursor:end]=v
                    cursor=end
                assert not ann
            print("validated",part.name,cursor,flush=True)
        assert cursor==n and not all_groups.intersection(group_set)
        all_groups.update(group_set)
        for arr in arrays.values():arr.flush()
    print("unique JPEGs",len(all_hashes),"disjoint layouts",len(all_groups),flush=True)
def fetch(split):
    return {k:np.load(CACHE/f"{split}_{k}.npy",mmap_mode="r") for k in ("g","p","a","t","y","box","uid")}
if __name__=="__main__":prepare()
