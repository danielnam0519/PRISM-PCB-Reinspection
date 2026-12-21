from pathlib import Path
import json,zipfile
from generate import OUT,ROOT

def build():
    target=ROOT/"outputs"/"PRISM_SMT_100K_dataset.zip"
    with zipfile.ZipFile(target,"w") as dst:
        for split in ("train","val","test"):
            merged={"info":{"description":"PRISM v2 synthetic SMT single-component crops", "split":split},"images":[],"annotations":[]}
            for source in sorted(OUT.glob(f"PRISM_{split}_*.zip")):
                with zipfile.ZipFile(source) as src:
                    doc=json.loads(src.read("annotations.json"));merged["categories"]=doc["categories"]
                    for im in doc["images"]:
                        name=im["file_name"]
                        data=src.read(name);im["file_name"]=f"{split}/{name}";dst.writestr(im["file_name"],data)
                    merged["images"].extend(doc["images"]);merged["annotations"].extend(doc["annotations"])
            dst.writestr(f"{split}/annotations.json",json.dumps(merged,separators=(",",":")),compress_type=zipfile.ZIP_DEFLATED)
        dst.write(OUT/"manifest.json","generation_manifest.json")
        dst.write(Path(__file__).with_name("generate.py"),"source/generate.py")
        dst.writestr("README.txt","PRISM v2. SYNTHETIC data only, generated procedurally. No AI-Hub images. 100,000 training, 5,000 validation, and 5,000 test images. Each image is a grayscale 96x96 inspection crop around one package. COCO coordinates use [x,y,width,height]. Normal images have zero annotations. Category 1 = shifted component; 2 = solder bridge. Resolve file_name relative to the root of this archive. IDs and layout_id are for joins/split QA only; use pixels as model input. The seed, sampled priors and per-shard counts are in generation_manifest.json. The seven original shards are merged into the three split folders.\n")
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert sum(n.endswith(".jpg") for n in z.namelist())==110000
    print(target,target.stat().st_size,flush=True)
if __name__=="__main__":build()
