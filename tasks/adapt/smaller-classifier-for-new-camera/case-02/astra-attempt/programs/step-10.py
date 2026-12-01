# WHY: Refine a nonnegative factorization of weight tensors; no examples or network results are used.
from pathlib import Path
code=r'''
import numpy as np
from sparse_decoder import sparse_decode
def refine_basis(raw,metric,P,importance,steps=12,penalty=2.):
    a=raw.reshape(len(raw),-1)
    gram=a@metric@a.T
    imp=np.maximum(np.asarray(importance),1e-10)
    imp/=np.mean(imp)
    targetnorm=np.sqrt(np.maximum(np.diag(gram),1e-12))
    shape=(P.shape[0],)+raw.shape[1:]
    def state(P):
        b=P@a
        bn=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",b,metric,b),1e-12))
        P=P/bn[:,None]
        b=(P@a).reshape(shape)
        D,err,defect=sparse_decode(raw,b,metric,top=6,penalty=penalty)
        e=np.eye(len(raw))-D@P
        er=np.einsum("ij,jk,ik->i",e,gram,e)
        value=np.sum(imp*(er+penalty*(defect*targetnorm)**2))
        return P,b,D,value,err,defect
    P,b,D,value,err,defect=state(P)
    history=[value]
    for step in range(steps):
        H=D.T@(imp[:,None]*D)
        ridge=.03*np.trace(H)/max(len(H),1)
        proposal=np.linalg.solve(H+ridge*np.eye(len(H)),
                                 D.T*imp[None,:]+ridge*P)
        accepted=None
        for rate in (1.,.5,.25,.125):
            trial=state((1-rate)*P+rate*proposal)
            if trial[3]<value*(1-1e-6):
                accepted=trial
                break
        if accepted is None:
            break
        P,b,D,value,err,defect=accepted
        history.append(value)
    return b,P,D,err,defect,np.array(history)
'''
Path("/work/refine_weights.py").write_text(code)
import sys
sys.path.insert(0,"/work")
import numpy as np
from design_utils import *
from refine_weights import refine_basis
S=np.load("/work/source_weights.npz")
C=np.load("/work/camera_projection.npz")
Z=np.load("/work/compression_state.npz")
L=np.load("/work/late_contraction.npz")
pos=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
raws=[C["kernels"]]
r=np.einsum("oihw,ij->ojhw",S["conv2_w"],Z["d1"])
raws.append(np.einsum("oip,pq->oiq",r.reshape(64,16,15),Z["spatial2"]).reshape(64,16,3,3))
r=np.einsum("oihw,ij->ojhw",S["conv3_w"],Z["d2"])
raws.append(np.einsum("oip,pq->oiq",r.reshape(96,32,9),Z["spatial3"]).reshape(96,32,3,3))
r=np.einsum("oihw,ij->ojhw",L["kernel"],Z["d3"])
r=np.einsum("oip,pq->oiq",r.reshape(128,64,81),Z["spatial4"]).reshape(128,64,3,3)
f=1-np.abs(np.arange(-1,2))/8
raws.append(r/f[None,None,:,None]/f[None,None,None,:])
metrics=[C["camera_gram"]+C["camera_noise"]]
for ch,ell,common in zip((Z["ch1"],Z["ch2"],Z["ch3"]),Z["ell"],(.3,.25,.35)):
    metrics.append(patch_metric(ch,pos,ell,common))
imps=[np.sum(S["conv2_w"]**2,axis=(0,2,3)),
      np.sum(S["conv3_w"]**2,axis=(0,2,3)),
      np.einsum("o,oihw->i",np.sum(L["head"]**2,axis=0),L["kernel"]**2),
      np.sum(L["head"]**2,axis=0)]
for i,(r,M,imp) in enumerate(zip(raws,metrics,imps),1):
    b,P,D,err,def,hist=refine_basis(r,M,Z[f"p{i}"],imp)
    print("layer",i,"refined weight error",round(float(err),4),
          "objective ratio",round(float(hist[-1]/hist[0]),4),
          "iterations",len(hist)-1,
          "triangle defect max",round(float(def.max()),4),
          "basis-coefficient norm",round(float(np.linalg.norm(P)),3))
