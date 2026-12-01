# WHY: Record the explicit weight-based interpretation and summarize existing
# EXECUTE measurements descriptively, without fitting or searching over maps.
import numpy as np
from scipy.special import softmax
f=np.array([0,1,4,3,5,6,2,7])
S=np.eye(8,dtype=np.float64)[f]
np.savez("/work/answer.npz",S=S)
outs=[]
for p in range(1,17):
    z=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved output keys:",z.files)
    key=next(k for k in z.files if "outputs" in k)
    outs.append(z[key])
L=np.concatenate(outs).reshape(-1,8,8)
print("Number of fixed renderings per breed:",len(L))
print("Mean logits (synthetic only)\n",np.round(L.mean(0),3))
print("Mean probabilities (synthetic only)\n",np.round(softmax(L,axis=-1).mean(0),3))
# Paired differences are descriptive diagnostics; no parameters are estimated.
pairs=[(0,1,0,1),(3,1,3,1),(7,1,7,1),
       (4,6,5,2),(5,2,6,4),(6,2,2,4)]
for ja,jb,ua,ub in pairs:
    d=(L[:,ja,ua]-L[:,ja,ub])-(L[:,jb,ua]-L[:,jb,ub])
    print("breed contrast",ja,jb,"unit contrast",ua,ub,
          "mean",round(float(d.mean()),3),"positive fraction",round(float((d>0).mean()),3))
print("Provisional mapping:",f.tolist())
np.save("/work/probe_logits_first32.npy",L)
