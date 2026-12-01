# WHY: Summarize EXECUTE results and compare only the candidate maps built before any behavioral measurements; no fitting or probe revision.
import numpy as np
from scipy.special import softmax
maps=np.load('/work/candidate_maps.npy')
outs=[]
for p in range(1,13):
    z=np.load(f'/work/pass_{p}.npz')
    if p==1: print("Saved result keys:",z.files)
    key=[k for k in z.files if 'outputs' in k][0]
    outs.append(z[key].reshape(-1,8))
L=np.concatenate(outs).reshape(24,8,8)
Q=softmax(L,axis=-1)
print("Mean logits, breed rows:\n",np.round(L.mean(0),2))
print("Mean probabilities, breed rows:\n",np.round(Q.mean(0),3))
for name,A in [('mean logits',L.mean(0)),('mean probabilities',Q.mean(0)),('log mean probabilities',np.log(Q.mean(0)))]:
    val=A[np.arange(8)[None,:],maps].sum(1)
    ii=np.argsort(-val)[:12]
    print(name,"top pre-existing maps:")
    for i in ii: print(round(float(val[i]),4),maps[i].tolist())
np.savez('/work/portrait_summary.npz',logits=L,probabilities=Q)
