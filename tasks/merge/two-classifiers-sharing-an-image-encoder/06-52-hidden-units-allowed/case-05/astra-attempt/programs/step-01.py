# WHY: Inspect weight signs and norms to identify units reducible exactly for all g >= 0.
import numpy as np
print(type(W))
print(list(W.keys()))
for s in ["A", "B"]:
    F=np.asarray(W[s+"_fc1_w"])
    b=np.asarray(W[s+"_fc1_b"])
    V=np.asarray(W[s+"_fc2_w"])
    pos=(F>=0).all(axis=1)&(b>=0)
    neg=(F<=0).all(axis=1)&(b<=0)
    print(s, "always linear:", int(pos.sum()), "always zero:", int(neg.sum()),
          "remaining:", int((~(pos|neg)).sum()))
    print("nonnegative rows:", int((F>=0).all(axis=1).sum()))
    print("bias min/max", b.min(),b.max())
    ix=np.flatnonzero(~(pos|neg))
    print("remaining indices",ix.tolist())
    print("remaining weight norms",np.linalg.norm(F[ix],axis=1))
    print("remaining output column norms",np.linalg.norm(V[:,ix],axis=0))
    print("negative entry counts", (F[ix]<0).sum(axis=1))
