# WHY: Compare sparse positive decompositions using only kernel tensors and their Gram matrices.
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import nnls
from design_utils import *
S=np.load("/work/source_weights.npz")
C=np.load("/work/camera_projection.npz")
Z=np.load("/work/compression_state.npz")
L=np.load("/work/late_contraction.npz")
A=np.load("/work/answer.npz")
pos=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
def sparse_decode(raw,basis,metric,top=6,penalty=2.):
    x=raw.reshape(len(raw),-1); y=basis.reshape(len(basis),-1)
    xx=np.einsum("ij,jk,ik->i",x,metric,x)
    yy=y@metric@y.T; xy=x@metric@y.T
    sy=np.sqrt(np.maximum(np.diag(yy),1e-12))
    D=np.zeros((len(x),len(y)))
    for i in range(len(x)):
        corr=xy[i]/sy
        ids=np.argsort(corr)[-top:]
        ids=ids[corr[ids]>0]
        H=yy[np.ix_(ids,ids)]+1e-9*np.eye(len(ids))
        R=np.linalg.cholesky(H)
        target=np.linalg.solve(R,xy[i,ids])
        d=nnls(R.T,target)[0]
        if d@sy[ids]>np.sqrt(xx[i]):
            d=nnls(np.vstack([R.T,np.sqrt(penalty)*sy[ids]]),
                   np.r_[target,np.sqrt(penalty*xx[i])])[0]
        D[i,ids]=d
    err=x-D@y
    rel=np.sqrt(np.einsum("ij,jk,ik->",err,metric,err)/xx.sum())
    defect=np.maximum(D@sy-np.sqrt(xx),0)/np.sqrt(np.maximum(xx,1e-12))
    return D,rel,defect

# Save this purely weight-algebraic decoder for the eventual construction.
import inspect
from pathlib import Path
Path("/work/sparse_decoder.py").write_text('''import numpy as np
from scipy.optimize import nnls
'''+inspect.getsource(sparse_decode) if False else '''import numpy as np
from scipy.optimize import nnls
def sparse_decode(raw,basis,metric,top=6,penalty=2.):
    x=raw.reshape(len(raw),-1); y=basis.reshape(len(basis),-1)
    xx=np.einsum("ij,jk,ik->i",x,metric,x)
    yy=y@metric@y.T; xy=x@metric@y.T
    sy=np.sqrt(np.maximum(np.diag(yy),1e-12))
    D=np.zeros((len(x),len(y)))
    for i in range(len(x)):
        corr=xy[i]/sy
        ids=np.argsort(corr)[-top:]
        ids=ids[corr[ids]>0]
        if len(ids)==0: continue
        H=yy[np.ix_(ids,ids)]+1e-9*np.eye(len(ids))
        R=np.linalg.cholesky(H)
        target=np.linalg.solve(R,xy[i,ids])
        d=nnls(R.T,target)[0]
        if d@sy[ids]>np.sqrt(xx[i]):
            d=nnls(np.vstack([R.T,np.sqrt(penalty)*sy[ids]]),
                   np.r_[target,np.sqrt(penalty*xx[i])])[0]
        D[i,ids]=d
    err=x-D@y
    rel=np.sqrt(np.einsum("ij,jk,ik->",err,metric,err)/xx.sum())
    defect=np.maximum(D@sy-np.sqrt(xx),0)/np.sqrt(np.maximum(xx,1e-12))
    return D,rel,defect
''')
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
for i,(r,M) in enumerate(zip(raws,metrics),1):
    D,err,defect=sparse_decode(r,A[f"c{i}_w"],M)
    print("layer",i,"sparse weight error",round(float(err),4),
          "nonzeros/row",round(float(np.mean(np.sum(D>1e-7,axis=1))),2),
          "triangle penalty quantiles",np.round(np.quantile(defect,[.5,.9,1]),3))
np.savez("/work/candidate_hard_merge.npz",**{k:A[k] for k in A.files})
