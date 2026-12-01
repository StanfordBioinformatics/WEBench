# WHY: Inspect weight signs and ranks to identify an exact, weight-only head compression.
import numpy as np
print(type(W))
for x in ("A", "B"):
    v = np.asarray(W[x+"_fc1_w"])
    b = np.asarray(W[x+"_fc1_b"])
    u = np.asarray(W[x+"_fc2_w"])
    pos = np.all(v >= 0, axis=1) & (b >= 0)
    neg = np.all(v <= 0, axis=1) & (b <= 0)
    print(x, "shapes", v.shape, u.shape)
    print("nonnegative units:", np.flatnonzero(pos).tolist(), "count", pos.sum())
    print("nonpositive units:", np.flatnonzero(neg).tolist(), "count", neg.sum())
    print("remaining units", (~(pos | neg)).sum())
    print("negative weights per row:", np.sum(v < 0, axis=1).tolist())
    print("bias range", b.min(), b.max(), "fc1 range", v.min(), v.max())
    print("fc2 centered-column norms", np.round(np.linalg.norm(u-u.mean(axis=0),axis=0), 4).tolist())
