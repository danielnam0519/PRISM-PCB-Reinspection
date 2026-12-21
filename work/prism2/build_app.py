import base64,io,json,zipfile
from pathlib import Path
import numpy as np
from detector import read_image, features, predictions, decide
from generate import OUT,ROOT,NAMES

HERE=Path(__file__).resolve().parent
def main():
    model=dict(np.load(OUT/"prism_weights.npz"))
    blob=lambda data:base64.b64encode(data).decode()
    weights={k:blob(np.asarray(v,dtype="<f4").tobytes()) for k,v in model.items() if k!="epoch"}
    rng=np.random.default_rng(830199); example_set={}
    with zipfile.ZipFile(OUT/"PRISM_test_01.zip") as z:
        doc=json.loads(z.read("annotations.json"))
        cls={a["image_id"]:a["category_id"] for a in doc["annotations"]}
        pool={i:[it for it in doc["images"] if cls.get(it["id"],0)==i] for i in range(3)}
        for vals in pool.values():rng.shuffle(vals)
        for block,counts in [("demo",(15,8,7)),("A",(10,5,5)),("B",(10,5,5))]:
            rows=[]
            for k,n in enumerate(counts):
                for _ in range(n):
                    item=pool[k].pop()
                    rows.append({"jpg":blob(z.read(item["file_name"])),"id":item["file_name"].split("/")[-1],"block":block,"truth":NAMES[k]})
            rng.shuffle(rows);example_set[block]=rows
        parity=[]
        for image in rng.choice(doc["images"],size=150,replace=False):
            pixels=read_image(io.BytesIO(z.read(image["file_name"])))
            scores,boxes=predictions(features(pixels[None]),model)
            label,margin=decide(scores,model["thresholds"])
            parity.append(dict(pixels=blob(pixels.tobytes()),label=int(label[0]),scores=scores[0].tolist(),boxes=boxes[0].tolist()))
    sets={"demo":example_set["demo"],"study":example_set["A"]+example_set["B"]}
    # Alternate display order within blocks, both participants see each image once.
    html=(HERE/"review.html").read_text(encoding="utf8").replace("/*ENGINE*/",(HERE/"inference.js").read_text(encoding="utf8")).replace("/*WEIGHTS*/",json.dumps(weights)).replace("/*SAMPLES*/",json.dumps(sets))
    (ROOT/"outputs/PRISM_review.html").write_text(html,encoding="utf8")
    (HERE/"parity.json").write_text(json.dumps({"w":weights,"cases":parity}))
if __name__=="__main__":main()
