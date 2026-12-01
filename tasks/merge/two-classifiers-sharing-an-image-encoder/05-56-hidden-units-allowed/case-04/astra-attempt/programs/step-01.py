# WHY: Inspect weights and identify fc1 units whose ReLU is provably linear on g >= 0.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for s in ("A", "B"):
    u=np.asarray(W[s+"_fc1_w"])
    b=np.asarray(W[s+"_fc1_b"])
    v=np.asarray(W[s+"_fc2_w"])
    pos=(u.min(axis=1)>=0)&(b>=0)
    neg=(u.max(axis=1)<=0)&(b<=0)
    print(s, "always-linear count",pos.sum(),"always-zero count",neg.sum(),
          "remaining",sum(~(pos|neg)))
    print("linear indices",np.flatnonzero(pos))
    print("remaining indices",np.flatnonzero(~(pos|neg)))
    print("bias range",b.min(),b.max(),"weight range",u.min(),u.max())
    print("output norms",np.linalg.norm(v,axis=0))
