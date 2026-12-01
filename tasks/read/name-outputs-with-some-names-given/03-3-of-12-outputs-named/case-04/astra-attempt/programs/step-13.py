# WHY: Measure sensitivity of the weight-only semantic comparison to uncertain trait weights.
import numpy as np
from collections import Counter
q=np.load("/work/semantic_prior.npz")
p=np.load("/work/trait_permutations.npy")
t=q["traits"]-q["traits"].mean(0)
g=q["groups"]-q["groups"].mean(0)
a=q["combined"]
components=np.zeros((len(p),11),np.float32)
for u in range(12):
    for v in range(u):
        components[:,:10]+=a[u,v]*(t[p[:,u]]*t[p[:,v]])
        components[:,10]+=a[u,v]*np.sum(g[p[:,u]]*g[p[:,v]],axis=1)
# These variations concern the hand-stated semantic prior, not any network run.
rng=np.random.default_rng(78231)
importance=np.exp(rng.normal(0,.5,(11,384)))
importance[10]=rng.uniform(0,.8,384)
wins=[]
marg=np.zeros((12,12))
for start in range(0,384,32):
    s=components@importance[:,start:start+32]
    best=np.argmax(s,axis=0)
    wins.extend(best.tolist())
    for k in best:marg[np.arange(12),p[k]]+=1
counts=Counter(wins)
print("Most frequent weight-geometry interpretations:")
for k,n in counts.most_common(12):print(n,p[k].tolist())
print("Sensitivity frequencies (not calibrated probabilities):")
np.set_printoptions(precision=2,suppress=True,linewidth=180)
print(marg/384)
A=np.array([7,3,10,8,2,1,4,11,0,6,9,5])
B=np.array([7,9,5,10,1,3,4,11,0,2,8,6])
base=np.r_[np.ones(10),.5]
scores=components@base
order=np.argsort(scores)[::-1]
for label,perm in [("trait-led A",A),("colour-group B",B)]:
    k=np.flatnonzero(np.all(p==perm,axis=1))[0]
    print(label,"score",scores[k],"rank",int(np.sum(scores>scores[k]))+1)
print("Top five under equal traits plus group weight .5:")
for k in order[:5]:print(float(scores[k]),p[k].tolist())
np.savez("/work/semantic_sensitivity.npz",frequencies=marg/384,components=components)
