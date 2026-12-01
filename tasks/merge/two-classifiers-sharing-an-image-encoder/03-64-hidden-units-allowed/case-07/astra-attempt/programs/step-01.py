# WHY: Inspect weight signs and ranks to find exact, input-independent head reductions.
import numpy as np
print("W type:", type(W))
for s in ("A", "B"):
    U = np.asarray(W[s+"_fc1_w"])
    b = np.asarray(W[s+"_fc1_b"])
    V = np.asarray(W[s+"_fc2_w"])
    pos = np.all(U >= 0, axis=1) & (b >= 0)
    neg = np.all(U <= 0, axis=1) & (b <= 0)
    zero_out = np.all(V == 0, axis=0)
    free = ~(pos | neg | zero_out)
    print(s, "linear", int(pos.sum()), "always-zero", int(neg.sum()),
          "zero-output", int(zero_out.sum()), "remaining", int(free.sum()))
    print("remaining indices:", np.flatnonzero(free))
    print("fc1 range:", U.min(), U.max(), "bias range:", b.min(), b.max())
    print("fc2 singular values:", np.linalg.svd(V - V.mean(axis=0), compute_uv=False))
    if pos.any():
        L = V[:,pos] @ U[pos]
        print("linear contribution singular values:",
              np.linalg.svd(L - L.mean(axis=0), compute_uv=False))
print("trunk last bias:", np.min(W["trunk_conv6_b"]), np.max(W["trunk_conv6_b"]))
