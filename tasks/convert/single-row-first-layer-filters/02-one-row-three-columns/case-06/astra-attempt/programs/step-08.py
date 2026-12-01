# WHY: Construct a candidate by optimizing only quadratic kernel invariants:
# DC sums, kernel norms, and translation inner products. A projection-distance
# penalty retains phase information. No behavioral data enters this objective.
import numpy as np
from scipy.optimize import minimize_scalar
pa=np.load("/work/projection_analysis.npz")
tm=np.load("/work/translation_metrics.npz")
src=np.asarray(W["conv1_w"],float).reshape(32,3,15)
q=pa["projected"];base=pa["dc_base"]
Qs=tm["source"];Qt=tm["target"]
def luma(k): return np.repeat(k.mean(1,keepdims=True),3,axis=1)
def bilinear(x,Q,y):
    return np.einsum("oi,ij,oj->o",x.reshape(32,-1),Q,y.reshape(32,-1))
out=base.copy(); allg=[]
for name,ws,qp,bs in [
    ("luminance",luma(src),luma(q),luma(base)),
    ("chrominance",src-luma(src),q-luma(q),base-luma(base))
]:
    qo=(qp-qp[:,:,::-1])/2
    qe=(qp+qp[:,:,::-1])/2-bs
    S=np.stack([bilinear(ws,Q,ws) for Q in Qs],1)
    B=np.stack([bilinear(bs,Q,bs) for Q in Qt],1)
    O=np.stack([bilinear(qo,Q,qo) for Q in Qt],1)
    E=np.stack([bilinear(qe,Q,qe) for Q in Qt],1)
    BE=np.stack([bilinear(bs,Q,qe) for Q in Qt],1)
    gains=np.ones((32,2))
    for i in range(32):
        budget=S[i,0]-B[i,0]
        eo,ee=O[i,0],E[i,0]
        if budget <= eo+ee or min(eo,ee) <= 1e-18:
            continue
        lo=ee/budget;hi=1-eo/budget
        def objective(v):
            aa=(1-v)*budget/eo
            bb=v*budget/ee
            pred=B[i]+aa*O[i]+bb*E[i]+2*np.sqrt(bb)*BE[i]
            spectral=((pred[1]-S[i,1])/S[i,0])**2
            spectral+=.5*((pred[2]-S[i,2])/S[i,0])**2
            distance=((np.sqrt(aa)-1)**2*eo+(np.sqrt(bb)-1)**2*ee)/S[i,0]
            return spectral+.1*distance
        res=minimize_scalar(objective,bounds=(lo,hi),method="bounded",
                            options={"xatol":1e-12})
        v=min([lo,hi,res.x],key=objective)
        gains[i]=[np.sqrt((1-v)*budget/eo),np.sqrt(v*budget/ee)]
    out+=gains[:,0,None,None]*qo+gains[:,1,None,None]*qe
    allg.append(gains)
    print(name,"odd/even gains",np.round(gains,3))
ES=np.stack([bilinear(src,Q,src) for Q in Qs],1)
ET=np.stack([bilinear(out,Q,out) for Q in Qt],1)
print("RGB-summed kernels",np.round(out.sum(1),3))
print("columns: source norm, target norm, source r2, target r2")
print(np.round(np.stack([np.sqrt(ES[:,0]),np.sqrt(ET[:,0]),
                         ES[:,1]/ES[:,0],ET[:,1]/ET[:,0]],1),3))
# Channel-Gram discrepancies are also weight-only diagnostics.
Fs=src.reshape(32,-1); Gs=Fs@Qs[0]@Fs.T
importance=np.sqrt(np.sum(np.asarray(W["conv2_w"])**2,axis=(0,2,3)))
for name,ww in [
    ("projection",q),
    ("single AC gain",base+pa["gain"][:,None,None]*pa["ac"]),
    ("block parity",np.load("/work/block_analysis.npz")["candidate"]),
    ("translation-corrected",out)
]:
    F=ww.reshape(32,-1);Gt=F@Qt[0]@F.T
    D=(Gt-Gs)*importance[:,None]*importance[None,:]
    print(name,"weighted kernel-Gram relative error",
          np.linalg.norm(D)/np.linalg.norm(Gs*importance[:,None]*importance[None,:]))
np.savez("/work/spectral_analysis.npz",candidate=out,gains=np.stack(allg))
