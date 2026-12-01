# WHY: Detect exact initialization-grid structure and dead-weight candidates using tensors alone.
import numpy as np
S=np.load("/work/source.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=170)
for name in ["W3","W4"]:
    X=S[name]
    grid=(np.abs(X)<=.0625)&(X*2**27==np.round(X*2**27))
    print(name,"grid fraction",grid.mean())
    for axis in [0,1]:
        f=grid.mean(axis=axis)
        inds=np.argsort(f)[-30:][::-1]
        print("axis",axis,"best grid fractions", list(zip(inds.tolist(),f[inds].tolist())))
    norms=np.linalg.norm(X,axis=1)
    print("small row norms", sorted(enumerate(norms),key=lambda t:t[1])[:20])
C=S["W3"]; D=S["W4"]; B=S["W2"]
g=(np.abs(C)<=.0625)&(C*2**27==np.round(C*2**27))
rows=np.where(g.mean(1)>.98)[0]; cols=np.where(g.mean(0)>.98)[0]
print("near-untouched W3 rows",rows,"b3",S["b3"][rows])
print("near-untouched W3 cols",cols,"b2",S["b2"][cols])
if len(cols): print("corresponding W2 rows\n",B[cols])
print("W4 column grid for W3 rows", ((np.abs(D[:,rows])<=.0625)&(D[:,rows]*2**27==np.round(D[:,rows]*2**27))).mean(0))
print("W2 row norms range", np.min(np.linalg.norm(B,axis=1)),np.max(np.linalg.norm(B,axis=1)))
