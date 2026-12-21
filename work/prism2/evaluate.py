from collections import Counter
import csv, io, json, platform, time, zipfile
import numpy as np
from detector import features,read_image,decide,predictions
from train import batch_predict,confusion,f1,iou
from generate import OUT,NAMES
from prepare import fetch

def queue_test(y,priority):
    r=np.random.default_rng(4925);norm=np.flatnonzero(y==0);bad=np.flatnonzero(y!=0)
    result=[]
    for k in (5,10,20):
        rows=[]
        for _ in range(200):
            ids=r.permutation(np.r_[r.choice(norm,100-k,replace=False),r.choice(bad,k,replace=False)])
            ranked=ids[np.argsort(-priority[ids],kind="stable")]
            def measure(ids):
                hits=(y[ids]!=0).cumsum()
                return [int(hits[19]),int(np.searchsorted(hits,(k+1)//2)+1)]
            rows.append(measure(ids)+measure(ranked))
        a=np.array(rows)
        result.append(dict(defects=k,replicates=len(a),random_top20=a[:,0].mean(),random_half=a[:,1].mean(),prism_top20=a[:,2].mean(),prism_half=a[:,3].mean()))
    return result

def evaluate():
    model=dict(np.load(OUT/"prism_weights.npz"));d=fetch("test"); y=d["y"]
    sc,bb=batch_predict(d,model);pred,priority=decide(sc,model["thresholds"])
    cm=confusion(y,pred);local={}
    for k in (1,2):
        yes=y==k;loc=iou(d["box"],bb[:,k-1]);correct=(pred==k)&yes&(loc>=.5)
        local[NAMES[k]]=dict(recall_at_iou50=float(correct.sum()/yes.sum()),precision_at_iou50=float(correct.sum()/max(1,(pred==k).sum())),mean_iou_on_true_class=float(loc[yes].mean()))
    with (OUT/"test_predictions.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["image_id","true_class","pred_class","priority_margin","shift_score","bridge_score","x1","y1","x2","y2"])
        for i in range(len(y)):
            w.writerow([d["uid"][i],NAMES[y[i]],NAMES[pred[i]],round(float(priority[i]),5),*np.round(sc[i],5),*(np.round(bb[i,pred[i]-1],2) if pred[i] else [""]*4)])
    print("test confusion",cm.tolist(),flush=True)
    # Time a warm single-crop pipeline, JPEG bytes in RAM, no disk or user-interface time.
    with zipfile.ZipFile(OUT/"PRISM_test_01.zip") as z:
        docs=json.loads(z.read("annotations.json"))
        r=np.random.default_rng(642); idx=r.permutation(len(docs["images"]))[:530]
        timings=[]
        for j,i in enumerate(idx):
            data=z.read(docs["images"][i]["file_name"])
            t0=time.perf_counter_ns()
            image=read_image(io.BytesIO(data));scores,_=predictions(features(image[None]),model)
            decide(scores,model["thresholds"])
            if j>=30:timings.append((time.perf_counter_ns()-t0)/1e6)
    result=dict(test_count=len(y),selected_epoch=int(model["epoch"]),thresholds=model["thresholds"].tolist(),class_names=NAMES,confusion=cm.tolist(),accuracy=float(np.trace(cm)/cm.sum()),per_class_f1=f1(cm).tolist(),macro_f1=float(f1(cm).mean()),localization=local,queue=queue_test(y,priority),latency_median_ms=float(np.median(timings)),latency_p95_ms=float(np.percentile(timings,95)),cpu=platform.processor(),model_bytes=(OUT/"prism_weights.npz").stat().st_size)
    (OUT/"results.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
if __name__=="__main__":evaluate()
