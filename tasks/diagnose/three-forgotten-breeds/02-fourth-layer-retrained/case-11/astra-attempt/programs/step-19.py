# WHY: Summarize already-observed EXECUTE logits without fitting or optimizing anything to them.
import numpy as np
from scipy.special import softmax
outs=[]
for p in range(1,9):
    f=np.load(f"/work/pass_{p}.npz")
    if p==1: print("saved result keys",f.files)
    key=next(k for k in f.files if "outputs" in k)
    a=f[key]
    print("pass",p,"shape",a.shape)
    outs.append(a.reshape(16,16))
L=np.stack(outs)
diag=np.diagonal(L,axis1=1,axis2=2)
comp=L.copy()
for j in range(16):comp[:,j,j]=-np.inf
margin=diag-comp.max(2)
pred=L.argmax(2)
print("unit: intended-cue wins/8, mean logit margin, max margin, largest logit over all probes")
for j in range(16):
    print(j,int((pred[:,j]==j).sum()),round(float(margin[:,j].mean()),3),
          round(float(margin[:,j].max()),3),round(float(L[:,:,j].max()),3))
print("Overall winning-output counts",np.bincount(pred.ravel(),minlength=16))
np.savez("/work/probe_summary.npz",logits=L,margin=margin)
