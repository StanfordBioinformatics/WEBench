# WHY: Analyze saved EXECUTE logits and compare only the candidate maps frozen before any execution.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
outs=[]
for p in range(1,9):
    f=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved keys:",f.files)
    key=[k for k in f.files if "outputs" in k][0]
    outs.append(f[key])
L=np.concatenate(outs).reshape(16,8,8)
P=softmax(L,axis=-1)
print("Mean probabilities, rows=breed, columns=unit:\n",P.mean(0))
print("Mean logits:\n",L.mean(0))
for q in [[0,1,3,4],[2,5,6,7]]:
    print("Quad",q)
    Q=softmax(L[:,:,q],axis=-1).mean(0)[q]
    print("Within-quad mean probabilities:\n",Q)
    print("Species mass:",P[:,q][:,:,q].sum(-1).mean(0))
maps=np.load("/work/candidate_maps.npy")
# Fixed candidate comparison, not an update to candidate scores or any network weights.
M=P.mean(0)
metrics={
    "sum mean probability":M[np.arange(8)[None,:],maps].sum(1),
    "sum log mean probability":np.log(M[np.arange(8)[None,:],maps]+1e-12).sum(1)
}
for name,v in metrics.items():
    print(name)
    for z in np.argsort(v)[-8:][::-1]: print(int(z),maps[z],float(v[z]))
np.save("/work/portrait_logits_16.npy",L)
