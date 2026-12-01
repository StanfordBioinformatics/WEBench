# WHY: Descriptively summarize saved EXECUTE outputs; no model, input, or answer is fitted.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
runs=[]
for p in range(1,9):
    d=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",d.files) if p==1 else None
    a=d[d.files[0]]
    runs.append(a.reshape(8,2,8))
L=np.concatenate(runs,axis=1)
np.save("/work/probe_logits_first16.npy",L)
print("Mean logits:\n",L.mean(1))
print("Mean softmax:\n",softmax(L,axis=-1).mean(1))
print("Winner counts:\n",np.array([np.bincount(a.argmax(1),minlength=8) for a in L]))
print("Paired mean logit differences:")
for a,b in [(0,1),(3,0),(4,0),(2,7),(6,7),(5,6)]:
    print(a,"minus",b,np.round((L[a]-L[b]).mean(0),3))
print("Within-quad centered means (descriptive, not probabilities):")
for ids in [[0,1,3,4],[2,5,6,7]]:
    A=L[ids].mean(1)[:,ids]
    print(ids, "\n",A-A.mean(0,keepdims=True)-A.mean(1,keepdims=True)+A.mean())
