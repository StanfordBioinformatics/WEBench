# WHY: Update fixed-family response summaries from saved logits; no network computation or fitting.
import numpy as np
from scipy.special import softmax
L=np.load("/work/probe_logits.npy")
for p,b in zip(range(27,35),range(10,18)):
    L[b]=np.load(f"/work/pass_{p}.npz")["source__outputs"]
np.save("/work/probe_logits.npy",L)
for name,idx in [("portrait",range(2,18)),("sitting",range(34,50))]:
    A=L[list(idx)].reshape(-1,8,8)
    print(name,"mean logits\n",np.round(A.mean(0),3))
    print(name,"mean probabilities\n",np.round(softmax(A,axis=-1).mean(0),3))
    print("Within-quad probabilities:")
    for j in range(8):
        q=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
        print(j,np.round(softmax(A[:,j][:,q],axis=-1).mean(0),3))
