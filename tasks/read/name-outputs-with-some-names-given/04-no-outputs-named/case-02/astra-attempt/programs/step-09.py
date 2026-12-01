# WHY: Enumerate partitions using weight-vector similarities only, and inspect
# regularized head-to-trunk alignments. No behavioral examples are used.
import numpy as np, itertools
np.set_printoptions(precision=3,suppress=True,linewidth=150)
F=W["fc2_w"]-W["fc2_w"].mean(0)
G=F@F.T
e,V=np.linalg.eigh(G)
B=(V*(1/(e+.1*e.max())))@V.T@F@W["fc1_w"]
np.save("/work/head_alignment.npy",B)
def cosine(x):
    x=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
    return x@x.T
def parts(xs):
    if not xs: yield (); return
    a=xs[0]
    for b,c in itertools.combinations(xs[1:],2):
        rest=tuple(v for v in xs if v not in (a,b,c))
        for p in parts(rest): yield ((a,b,c),)+p
remaining=tuple(u for u in range(12) if u not in (2,3,7))
P=list(parts(remaining))
for name,X in [("fc2",F),("head product",F@W["fc1_w"]),("head alignment",B)]:
    C=cosine(X)
    ranked=sorted(((sum(C[a,b]+C[a,c]+C[b,c] for a,b,c in p),p) for p in P),reverse=True)
    print(name,"best dog triplets:")
    for score,p in ranked[:8]: print(round(score,3),p)
print("head-alignment cosine\n",cosine(B))
