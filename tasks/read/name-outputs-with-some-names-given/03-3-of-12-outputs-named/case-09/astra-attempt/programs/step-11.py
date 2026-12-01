# WHY: Quantify how the weight-only graph assignment changes under uncertainty
# in hand-specified breed appearance descriptors; no network evaluations are used.
import numpy as np
from collections import Counter
A=np.load("/work/static_weights.npz")
Q=np.load("/work/appearance_alignment.npz")
perms=Q["perms"].astype(np.int16)
B=Q["descriptors"]
def gram(F):
    F=F-F.mean(0)
    F=F/np.maximum(np.linalg.norm(F,axis=1,keepdims=True),1e-12)
    return F@F.T
F=A["fc2_w"]; M=A["fc1_w"]
C=sum([gram(F),gram(F@M),gram(np.maximum(F,0)),
       gram(np.maximum(F,0)@M),gram(np.maximum(F@M,0))])/5
i,j=np.triu_indices(12,1)
inv=np.argsort(perms,axis=1)
Y=C[inv[:,i],inv[:,j]].astype(np.float32)
rng=np.random.default_rng(17491)
# Uncertainty ranges are defined by coat-color variability and phenotype ambiguity.
radius=np.tile([.15,.15,.12,.10,.10,.10,.10,.08],(12,1))
radius[[4,5,6,8],2]=.03
radius[[4,6,7,11],3]=.05
radius[[0,1,3,5,10],3]=.03
radius[[6,8],0]=.08
radius[[7,11],0]=.03
Hs=[]
for t in range(256):
    Bt=np.clip(B+rng.uniform(-1,1,B.shape)*radius,0,1)
    w=np.array([1,1,1,1,.5,.5,.5,.3])*np.exp(rng.normal(0,.35,8))
    H=gram((Bt-Bt.mean(0))*np.sqrt(w))
    Hs.append(H[i,j])
Hs=np.array(Hs,dtype=np.float32).T
scores=Y@Hs
best=np.argmax(scores,axis=0)
counts=Counter(map(int,best))
print("Most frequent complete alignments (of 256 prior variants):")
for k,n in counts.most_common(10):
    print(n,perms[k].tolist())
mean_score=scores.mean(1)
order=np.argsort(mean_score)[-5:][::-1]
print("Largest mean scores")
for k in order:
    print(round(float(mean_score[k]),4),perms[k].tolist())
print("Per-unit leading assignment frequencies")
for u in range(12):
    ct=Counter(map(int,perms[best,u]))
    print(u,ct.most_common(4))
np.savez_compressed("/work/prior_sensitivity.npz",
                   mean_score=mean_score,best_indices=best)
