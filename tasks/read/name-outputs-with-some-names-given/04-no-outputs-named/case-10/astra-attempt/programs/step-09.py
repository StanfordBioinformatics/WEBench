# WHY: Compare weight geometry with a fixed, hand-stated table of general breed traits.
# This uses no photographs, labels attached to inputs, or network evaluations.
import numpy as np
from itertools import product
W=np.load("/work/weights.npz")
names=["Abyssinian","American Pit Bull Terrier","Beagle","Bengal","Birman",
       "Maine Coon","Miniature Pinscher","Newfoundland","Ragdoll",
       "Saint Bernard","Scottish Terrier","Siamese"]
# Columns: feline, pale coat, warm coat, dark coat, long fur, upright ears,
# broad face, light facial blaze, large apparent build, strong coat markings.
traits=np.array([
 [1,.1,.95,.2,.05,1,.2,.0,.2,.15],
 [0,.4,.35,.4,.05,.5,1,.5,.6,.3],
 [0,.65,.7,.5,.1,.05,.5,.8,.35,.85],
 [1,.2,.7,.45,.1,1,.35,.1,.4,1],
 [1,.8,.3,.35,.8,1,.5,.15,.45,.65],
 [1,.3,.5,.5,1,1,.65,.3,.8,.8],
 [0,.05,.6,.85,.05,1,.2,.0,.15,.7],
 [0,.1,.2,.95,1,.05,.95,.05,1,.1],
 [1,.9,.25,.3,.9,1,.65,.7,.7,.65],
 [0,.8,.6,.45,.75,.05,1,.85,1,.85],
 [0,.1,.1,.9,.75,1,.55,.0,.25,.15],
 [1,.6,.4,.5,.05,1,.15,.0,.2,.65],
],float)
# Use centered trait geometry, with equal column weights; this is only a coarse cross-check.
A=traits-traits.mean(0)
A/=np.sqrt(np.mean(A*A,axis=0,keepdims=True))+1e-12
sem=A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
F=W["fc2_w"]; C=F-F.mean(0); D=C@W["fc1_w"]
def cos(X):
    return X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
sim=(cos(C)+cos(D))/2
base=np.array([1,8,6,10,11,4,0,7,3,5,2,9])
pairs=[(1,5),(6,8),(3,7),(10,11)]
ranking=[]
for bits in product([0,1],repeat=4):
    p=base.copy()
    for sw,(a,b) in zip(bits,pairs):
        if sw: p[a],p[b]=p[b],p[a]
    val=np.sum(np.triu(sim*sem[np.ix_(p,p)],1))
    ranking.append((float(val),bits,p))
print("Pair swaps are Ragdoll/Birman, Abyssinian/Bengal, Scottish/Newfoundland, Beagle/Saint Bernard.")
for val,bits,p in sorted(ranking,key=lambda z:-z[0]):
    print(round(val,4),bits,p.tolist())
np.savez("/work/trait_crosscheck.npz", traits=traits, weight_similarity=sim,
         semantic_similarity=sem, tentative_assignment=base)
