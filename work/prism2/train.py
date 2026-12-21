import json
import numpy as np
from detector import apply_net,predictions,decide,untranspose
from generate import OUT
from prepare import fetch

def init_net(r,d,h):
    return [r.normal(0,np.sqrt(2/d),(d,h)).astype("f4"),np.zeros(h,"f4"),r.normal(0,.035,(h,5)).astype("f4"),np.zeros(5,"f4")]

def step(params,adam,x,y,target,iteration,rate):
    x=x.astype("f4")/128.-.76
    h=np.maximum(x@params[0]+params[1],0)
    raw=h@params[2]+params[3]
    prob=1/(1+np.exp(-np.clip(raw[:,0],-25,25)))
    delta=np.zeros_like(raw)
    delta[:,0]=(prob-y)/len(x)
    pos=(y==1)
    if pos.any():
        delta[pos,1:]=.32*np.clip(raw[pos,1:]-target[pos],-1,1)/(4*pos.sum())
    dh=(delta@params[2].T)*(h>0)
    grads=[x.T@dh,dh.sum(0),h.T@delta,delta.sum(0)]
    for i,(param,grad) in enumerate(zip(params,grads)):
        m,v=adam[i];m*=.9;m+=.1*grad;v*=.999;v+=.001*(grad*grad)
        param-=rate*np.sqrt(1-.999**iteration)/(1-.9**iteration)*m/(np.sqrt(v)+1e-8)

def confusion(y,pred):
    return np.bincount(3*np.asarray(y,dtype=int)+pred,minlength=9).reshape(3,3)
def f1(cm):
    return 2*np.diag(cm)/np.maximum(cm.sum(0)+cm.sum(1),1)
def batch_predict(d,model):
    sc=[];bb=[]
    for i in range(0,len(d["y"]),128):
        sl=slice(i,i+128)
        scores,boxes=predictions([d[k][sl] for k in ("g","p","a","t")],model)
        sc.append(scores);bb.append(boxes)
    return np.concatenate(sc),np.concatenate(bb)
def iou(gt,bb):
    inter=np.maximum(np.minimum(gt[:,2:],bb[:,2:])-np.maximum(gt[:,:2],bb[:,:2]),0).prod(1)
    return inter/np.maximum(1,(gt[:,2:]-gt[:,:2]).prod(1)+(bb[:,2:]-bb[:,:2]).prod(1)-inter)

def train():
    d=fetch("train");val=fetch("val")
    r=np.random.default_rng(5312)
    nets={"s":init_net(r,1024,64),"b":init_net(r,169,40)}
    adam={k:[(np.zeros_like(v),np.zeros_like(v)) for v in net] for k,net in nets.items()}
    truth=untranspose(d["box"],d["t"])
    a=d["a"];cent=(truth[:,:2]+truth[:,2:])*.5
    loc=(((a[:,1:,:2]+a[:,1:,2:])*.5-cent[:,None,:])**2).sum(2).argmin(1)
    best=-1;it=0;log=[]
    for epoch in range(1,11):
        order=r.permutation(len(truth))
        for st in range(0,len(order),256):
            ids=order[st:st+256];y=d["y"][ids];it+=1
            lr=.0015 if epoch<=5 else .00065
            step(nets["s"],adam["s"],d["g"][ids],(y==1).astype("f4"),(truth[ids]-a[ids,0])/8,it,lr)
            anchors=r.integers(0,10,(len(ids),3))
            has=y==2; anchors[has,0]=loc[ids[has]]
            rid=np.repeat(ids,3);cand=anchors.ravel()
            pos=(d["y"][rid]==2)&(cand==loc[rid])
            step(nets["b"],adam["b"],d["p"][rid,cand],pos.astype("f4"),(truth[rid]-a[rid,1+cand])/8,it,lr)
        model={f"{k}{i}":w for k,net in nets.items() for i,w in enumerate(net)}
        scores,boxes=batch_predict(val,model);vy=val["y"]
        opt=(-1,None,None)
        for s in (.25,.4,.5,.65,.8):
            for b in (.2,.35,.5,.65,.8,.9):
                th=np.array([s,b],dtype="f4")
                pred,_=decide(scores,th);macro=f1(confusion(vy,pred)).mean()
                if macro>opt[0]: opt=(macro,th,pred)
        macro,th,pred=opt
        recalls=[]
        for k in (1,2):
            yes=vy==k
            recalls.append(float(np.mean((iou(val["box"][yes],boxes[yes,k-1])>=.5)&(pred[yes]==k))))
        key=float((macro+np.mean(recalls))/2)
        print("epoch",epoch,"validation macro-F1",round(macro,4),"localized recall",np.round(recalls,3),flush=True)
        log.append(dict(epoch=epoch,macro_f1=float(macro),localized_recall=recalls,selection_score=key))
        if key>best:
            best=key
            np.savez(OUT/"prism_weights.npz",**model,thresholds=th,epoch=epoch)
    (OUT/"training_history.json").write_text(json.dumps(log,indent=2))
if __name__=="__main__":train()
