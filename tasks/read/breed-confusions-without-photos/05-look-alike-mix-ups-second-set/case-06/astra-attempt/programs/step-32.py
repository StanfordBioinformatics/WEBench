# WHY: Descriptively compare two predeclared probe families using saved EXECUTE results only.
import numpy as np
from scipy.special import softmax
executed=list(range(10))+list(range(34,50))
L=np.full((50,16,8),np.nan)
for p,b in enumerate(executed,1):
    L[b]=np.load(f"/work/pass_{p}.npz")["source__outputs"]
np.save("/work/probe_logits.npy",L)
for name,idx in [("portraits",list(range(2,10))),("sitting",list(range(34,50)))]:
    A=L[idx].reshape(-1,8,8)
    print(name,"samples per breed",len(A))
    print("Mean logits\n",np.round(A.mean(0),3))
    print("Mean probabilities\n",np.round(softmax(A,axis=-1).mean(0),3))
    print("Within-quad mean probabilities:")
    for j in range(8):
        q=[0,3,5,6] if j in [0,3,5,6] else [1,2,4,7]
        print(j,q,np.round(softmax(A[:,j][:,q],axis=-1).mean(0),3))
