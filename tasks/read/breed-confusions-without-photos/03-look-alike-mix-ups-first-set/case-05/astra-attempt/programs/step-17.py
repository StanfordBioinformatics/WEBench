# WHY: Summarize existing EXECUTE measurements and inspect filter geometry; no fitting or network evaluation.
import numpy as np
from scipy.special import softmax
z=np.load("/work/source_weights.npz")
for i in [1,4]: print("pass file keys",i,np.load(f"/work/pass_{i}.npz").files)
def outputs(i):
    a=np.load(f"/work/pass_{i}.npz")
    return a[a.files[0]]
P=np.concatenate([outputs(i) for i in range(4,12)]).reshape(16,8,8)
names=["ruddy short cat","brown spotted cat","fawn large-ear dog","silver spotted cat",
       "black-white flat dog","shaggy tabby cat","gold fluffy dog","tan-gray silky dog"]
for j,n in enumerate(names):
    print(n)
    print(" mean logits",np.round(P[:,j].mean(0),2))
    print(" mean probabilities",np.round(softmax(P[:,j],axis=1).mean(0),3))
    print(" contrasts (0-5,1-3,2-7,4-6)",
          np.round(np.stack([P[:,j,a]-P[:,j,b] for a,b in [(0,5),(1,3),(2,7),(4,6)]],1).mean(0),3))
A=np.load("/work/products.npz")["conv2"]
F=z["conv1_w"]
lum=F.sum(axis=1)
C=F.sum((2,3))
for pair in [(0,5),(2,7)]:
    d=A[pair[0]]-A[pair[1]]
    print("Weight contrast",pair)
    for k in np.argsort(-np.abs(d))[:12]:
        # Spatial moments and finite-difference energies of weight kernels only.
        L=lum[k]
        ex=np.sum(np.diff(L,axis=1)**2)
        ey=np.sum(np.diff(L,axis=0)**2)
        print(int(k),"coefficient",round(float(d[k]),2),"RGB sums",np.round(C[k],2),
              "x/y difference energy",np.round([ex,ey],2),"kernel",np.round(L,2).tolist())
