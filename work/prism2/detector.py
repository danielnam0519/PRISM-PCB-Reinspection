"""CPU-only optical detector. All proposal coordinates are estimated from pixels."""
import numpy as np
from PIL import Image

def read_image(stream):
    with Image.open(stream) as im:
        return np.asarray(im.convert("L").resize((96,96), Image.Resampling.BILINEAR))

def features(batch):
    raw=batch.astype(np.float32)
    batch_size=len(raw)
    idx=np.arange(batch_size)
    bg=np.median(raw[:,::4,::4],axis=(1,2))[:,None,None]
    hi=np.max(raw,axis=(1,2))[:,None,None]
    normalized=np.clip((raw-bg)/np.maximum(hi-bg,30),-.65,1)
    metal=np.maximum(normalized-.49,0)**2
    coords=np.arange(96,dtype=np.float32)
    def moments(profile):
        weights=profile/np.maximum(profile.sum(1,keepdims=True),1e-5)
        center=weights@coords
        variance=(weights*(coords[None,:]-center[:,None])**2).sum(1)
        return center,variance
    cx,vx=moments(metal.sum(1));cy,vy=moments(metal.sum(2))
    transpose=vy>vx
    canonical=np.where(transpose[:,None,None],normalized.transpose(0,2,1),normalized)
    cx,cy=np.where(transpose,cy,cx),np.where(transpose,cx,cy)
    metal=np.maximum(canonical-.49,0)**2
    left=metal*(coords[None,None,:]<cx[:,None,None])
    right=metal-left
    centers=[]
    for side in (left,right):
        px,_=moments(side.sum(1));py,var=moments(side.sum(2))
        pitch=np.clip(np.sqrt(var/2.916667),5.8,8.5)
        for j in range(-2,3):
            centers.append(np.stack([px,py+j*pitch],axis=1))
    points=np.stack(centers,axis=1)
    def sample(x,y):
        return canonical[idx.reshape((-1,)+(1,)*(x.ndim-1)),np.clip(y,0,95),np.clip(x,0,95)]
    gx,gy=np.meshgrid(np.arange(-32,32,2),np.arange(-32,32,2))
    view=sample(np.rint(cx[:,None,None]+gx).astype(int),np.rint(cy[:,None,None]+gy).astype(int))
    gx,gy=np.meshgrid(np.arange(-6,7),np.arange(-6,7))
    patches=sample(np.rint(points[:,:,0,None,None]+gx).astype(int),np.rint(points[:,:,1,None,None]+gy).astype(int))
    pack=lambda f: np.asarray(np.clip((f+.65)*150,0,255),np.uint8)
    shift_box=np.stack([cx-26,cy-24,cx+26,cy+24],axis=1)
    bridge_boxes=np.concatenate([points-[4.5,6],points+[4.5,6]],axis=2)
    anchors=np.concatenate([shift_box[:,None,:],bridge_boxes],axis=1).astype(np.float32)
    return pack(view.reshape(batch_size,-1)),pack(patches.reshape(batch_size,10,-1)),anchors,transpose

def apply_net(x,net):
    x=x.astype(np.float32)/128.-.76
    hidden=np.maximum(x@net[0]+net[1],0)
    return hidden@net[2]+net[3]

def untranspose(box,t):
    return np.where(t[:,None],box[:,[1,0,3,2]],box)

def predictions(feat, model):
    g,p,anc,t=feat
    head=lambda name: [model[f"{name}{i}"] for i in range(4)]
    shift=apply_net(g,head("s"))
    bridge=apply_net(p.reshape(-1,p.shape[-1]),head("b")).reshape(len(g),10,5)
    i=np.arange(len(g)); j=bridge[:,:,0].argmax(1)
    scores=np.stack([shift[:,0],bridge[i,j,0]],axis=1)
    scores=1/(1+np.exp(-np.clip(scores,-30,30)))
    sb=np.clip(anc[:,0]+shift[:,1:]*8,0,96)
    bb=np.clip(anc[i,j+1]+bridge[i,j,1:]*8,0,96)
    for box in (sb,bb):
        box[:,0:2]=np.minimum(box[:,0:2],95)
        box[:,2:4]=np.maximum(box[:,2:4],box[:,0:2]+1)
    return scores,np.stack([untranspose(sb,t),untranspose(bb,t)],axis=1)

def decide(scores,thresholds):
    # A score exactly at its validation threshold maps to a calibrated margin of zero.
    p=np.clip(scores,1e-6,1-1e-6)
    m=np.log(p/(1-p))-np.log(thresholds/(1-thresholds))
    label=np.where(m.max(1)>=0,m.argmax(1)+1,0)
    return label,m.max(1)
