"""Reconstruct seven generator shards from the released ZIP for the training scripts."""
import sys,json,zipfile
from pathlib import Path
from generate import OUT
def main(path):
    OUT.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(path) as src:
        (OUT/"manifest.json").write_bytes(src.read("generation_manifest.json"))
        for split in ("train","val","test"):
            d=json.loads(src.read(f"{split}/annotations.json"));groups=d["images"]
            anns={a["image_id"]:a for a in d["annotations"]}
            for n,st in enumerate(range(0,len(groups),20000),1):
                batch=groups[st:st+20000]; part=dict(d,images=[],annotations=[])
                with zipfile.ZipFile(OUT/f"PRISM_{split}_{n:02d}.zip","w") as dst:
                    for im in batch:
                        name=im["file_name"];new=name.split("/",1)[1]
                        dst.writestr(new,src.read(name));part["images"].append(dict(im,file_name=new))
                        if im["id"] in anns:part["annotations"].append(anns[im["id"]])
                    dst.writestr("annotations.json",json.dumps(part,separators=(",",":")),compress_type=zipfile.ZIP_DEFLATED)
if __name__=="__main__":main(Path(sys.argv[1]))
