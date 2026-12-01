# WHY: Compare weight-derived motifs across units and enumerate weight-similarity triplet partitions.
import numpy as np
from itertools import combinations
A=np.load("/work/weights_copy.npz")
D=np.load("/work/spatial_dictionary_motifs.npz")
c=D["c1"].reshape(32,32,32,12)
m=c[:,8:24,8:24].mean((1,2)).T
z=(m-m.mean(0))/(m.std(0)+1e-10)
np.set_printoptions(precision=2,suppress=True,linewidth=200)
print("Standardized central first-layer coefficient contrasts (units x channels):")
print(z)
print("Channel keys")
for j in (7,12,13,14,16,18,20,21,22,25,28,31):
    print(j, np.round(A["conv1_w"][j].sum((1,2)),2),"contrast",np.round(z[:,j],2))
rgb=D["rgb"]
print("Class-centered RGB averages",np.round((rgb.mean((2,3))-rgb.mean((0,2,3)))*100,3))
F=A["fc2_w"];F=F-F.mean(0)
G=F@A["fc1_w"]
def sim(x):
    x=x-x.mean(0);x=x/np.linalg.norm(x,axis=1,keepdims=True)
    return x@x.T
print("FC1-composed similarity:\n",np.round(sim(G),2))
def parts(items):
    if not items:
        yield ();return
    a=items[0]
    for b,c in combinations(items[1:],2):
        rest=tuple(t for t in items if t not in (a,b,c))
        for p in parts(rest):yield ((a,b,c),)+p
P=list(parts(tuple(range(12))))
for name,Q in (("head",sim(F)),("composed",sim(G)),("inverse-head",sim(D["g"].T))):
    scores=[sum(Q[a,b]+Q[a,c]+Q[b,c] for a,b,c in p) for p in P]
    ix=np.argsort(scores)[-6:][::-1]
    print(name,[(round(scores[i],3),P[i]) for i in ix])
