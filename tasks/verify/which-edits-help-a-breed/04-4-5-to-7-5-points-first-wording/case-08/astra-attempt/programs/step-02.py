# WHY: Compare edits with head weights and inspect weight-derived constraints on ReLU features.
import numpy as np
Z = np.load("/work/weights.npz")
A,B,b = Z["fc2_w"],Z["fc1_w"],Z["fc1_b"]
C=[8,17,3,9,19,0,13,11,12,15]
print("fc1 bias:", np.round(b,4))
print("fc1 row min/max/norm and fc2 column norm:")
stats=np.c_[B.min(1),B.max(1),np.linalg.norm(B,axis=1),b,np.linalg.norm(A,axis=0)]
for k in range(128):
    print(k, np.round(stats[k],5))
print("certified dead head rows",np.where((B.max(1)<=0)&(b<=0))[0])
for j,c in enumerate(C):
    D=Z[f"edit{j}_dw"]
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        d=D[r]
        ids=np.argsort(-np.abs(d))[:16]
        print("row",r,"largest (index, delta, fc2):",
              [(int(k),round(d[k],5),round(A[r,k],5)) for k in ids])
        print("cosine to head rows",np.round((A@d)/(np.linalg.norm(A,axis=1)*np.linalg.norm(d)),3))
        print("bias dot",d@np.maximum(b,0),"dB norm",np.linalg.norm(d@B))
