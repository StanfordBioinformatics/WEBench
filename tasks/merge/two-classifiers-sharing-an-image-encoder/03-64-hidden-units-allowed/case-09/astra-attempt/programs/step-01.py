# WHY: Inspect source-weight signs and ranks to find exact, domain-valid head simplifications.
import numpy as np
print("Arrays:", list(W.keys()))
for name in ("A", "B"):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    pos = np.all(U >= 0, axis=1) & (b >= 0)
    neg = np.all(U <= 0, axis=1) & (b <= 0)
    free = ~(pos | neg)
    print(name, "always linear", int(pos.sum()), "always zero", int(neg.sum()),
          "remaining", int(free.sum()))
    print("remaining indices", np.flatnonzero(free).tolist())
    print("fc1 weight/bias ranges", U.min(), U.max(), b.min(), b.max())
    print("centered fc2 rank", np.linalg.matrix_rank(V - V.mean(axis=0)))
    print("remaining incoming norms", np.linalg.norm(U[free], axis=1))
    print("remaining outgoing centered norms",
          np.linalg.norm((V - V.mean(axis=0))[:, free], axis=0))
