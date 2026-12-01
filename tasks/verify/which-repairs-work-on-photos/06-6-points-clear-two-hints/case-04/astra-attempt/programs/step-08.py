# WHY: Resolve whether candidate 2/3 contains an exact float32 head difference; inspect only tensors.
import numpy as np
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D=W["cand3_U2"]@W["cand3_V2"].T
def stats(X):
    F=X.astype(np.float32)
    r=abs(X-F.astype(float))/np.maximum(abs(np.spacing(F)).astype(float),1e-45)
    return (float(np.mean(r)),float(np.median(r)),float(np.mean(r<1e-4)),float(np.max(abs(X-F.astype(float)))))
for s in [.046875,.09375,.15625,.234375,.28125,.46875,.703125,.9375,1.40625,1.875]:
    print("s",s,"endpoint",stats(B+D/s),"delta",stats(D/s))
# Broader rational scale check, retaining no behavioral information.
scales=np.unique(np.concatenate([np.arange(1,2049)/1024,np.arange(1,501)/1000,np.array([.46875/k for k in range(1,17)])]))
ss=np.array([stats(B+D/s)[0] for s in scales])
ix=np.argsort(ss)[:12]
print("best",[(float(scales[k]),stats(B+D/scales[k])) for k in ix])
print("candidate2 edit lattice (weights only)",stats((W["cand2_U2"]@W["cand2_V2"].T)[:,:128]))
