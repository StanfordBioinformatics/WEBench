# WHY: Save the verdicts from the per-layer robust median comparison; no network behavior is evaluated.
import numpy as np
z=np.load("/work/head_diagnostics.npz")
A1,D1,D2=[z[k] for k in ("A1","D1","D2")]
s=A1[:,:128].mean(axis=1)
d=D1[:,:,:128].mean(axis=2)
gain=-(d@s)/(s@s)
orth=np.linalg.norm(d+gain[:,None]*s,axis=1)/np.linalg.norm(s)
F=np.column_stack([
    gain, orth,
    np.linalg.norm(D2[:,:,:128],axis=(1,2)),
    np.linalg.norm(D1[:,:,128],axis=1),
    np.linalg.norm(D2[:,:,128],axis=1)
])
median=np.median(F,axis=0)
mad=np.median(np.abs(F-median),axis=0)
deviation=np.abs(F-median)/np.maximum(mad,1e-12)
verdicts=[]
for raw in (deviation.max(axis=1),np.linalg.norm(deviation,axis=1)):
    score=np.log1p(raw)
    order=np.argsort(score)
    cuts=np.arange(3,8)
    cut=int(cuts[np.argmax(np.diff(score[order])[cuts-1])])
    accept=np.zeros(10,dtype=np.float64)
    accept[order[:cut]]=1.0
    verdicts.append(accept)
assert np.array_equal(verdicts[0],verdicts[1])
accept=verdicts[0]
np.savez("/work/answer.npz",accept=accept)
print("accept:",accept)
print("dtype:",accept.dtype,"shape:",accept.shape)
