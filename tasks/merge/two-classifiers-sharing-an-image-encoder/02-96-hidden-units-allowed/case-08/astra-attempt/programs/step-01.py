# WHY: Inspect supplied weights for fc1 units whose ReLUs are redundant on g >= 0.
import numpy as np
print(type(W))
print(list(W.keys()))
for head in ("A","B"):
    U = np.asarray(W[head+"_fc1_w"])
    b = np.asarray(W[head+"_fc1_b"])
    V = np.asarray(W[head+"_fc2_w"])
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    neg = (U.max(axis=1) <= 0) & (b <= 0)
    print(head, "always affine:", int(pos.sum()), "always zero:", int(neg.sum()),
          "remaining:", int((~(pos|neg)).sum()))
    print("fc1 weight range", U.min(), U.max(), "bias range", b.min(), b.max())
    print("fc2 range", V.min(), V.max())
    print("affine indices", np.flatnonzero(pos))
    print("other incoming min/max/bias",
          np.column_stack([U.min(1), U.max(1), b])[~(pos|neg)])
np.savez("/work/source_weights.npz", **{k: np.array(v) for k,v in W.items()})
