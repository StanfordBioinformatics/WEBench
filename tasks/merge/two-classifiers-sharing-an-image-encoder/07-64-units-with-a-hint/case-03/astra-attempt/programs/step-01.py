# WHY: Inspect weights and sign constraints without evaluating any network.
import numpy as np
print("Arrays:", sorted(W.keys()))
for name in ("A", "B"):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    neg = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "linear:", int(pos.sum()), "inactive:", int(neg.sum()),
          "other:", int((~(pos | neg)).sum()))
    print("linear indices", np.where(pos)[0])
    print("other indices", np.where(~(pos|neg))[0])
    print("fc1 row norms", np.quantile(np.linalg.norm(U,axis=1), [0,.1,.5,.9,1]))
    print("fc2 col norms", np.quantile(np.linalg.norm(V-V.mean(axis=0),axis=0), [0,.1,.5,.9,1]))
    print("bias range", b.min(), b.max())
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
