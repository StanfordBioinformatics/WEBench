# WHY: Summarize the completed comparison bank and write the diagnosis mask; no weights are changed.
import numpy as np
Y=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(16,16) for p in range(25,33)])
meta=np.load("/work/anatomy_meta.npy")
P=np.exp(Y-Y.max(1,keepdims=True));P/=P.sum(1,keepdims=True)
print("Anatomy bank: unit, intended wins/16, mean intended probability, maximum intended probability")
for j in [1,5,6,12,9,14,11,15]:
    inds=np.flatnonzero(meta[:,1]==j)
    print(j,int((Y[inds].argmax(1)==j).sum()),round(P[inds,j].mean(),4),round(P[inds,j].max(),4))
mask=np.zeros(16,dtype=np.float64)
mask[[1,6,12]]=1.0
np.savez("/work/answer.npz",mask=mask)
print("Saved mask:",mask)
