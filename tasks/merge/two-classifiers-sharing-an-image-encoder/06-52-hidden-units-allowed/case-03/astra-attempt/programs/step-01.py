# WHY: Inspect weight signs and ranks to identify fc1 units that are linear for every nonnegative pooled feature vector.
import numpy as np
print("Weight keys:", list(W.keys()))
for head in ("A", "B"):
    U = np.asarray(W[head+"_fc1_w"])
    b = np.asarray(W[head+"_fc1_b"])
    V = np.asarray(W[head+"_fc2_w"])
    pos = np.all(U >= 0, axis=1) & (b >= 0)
    neg = np.all(U <= 0, axis=1) & (b <= 0)
    print(head, "nonnegative units:", int(pos.sum()), "identically inactive:", int(neg.sum()),
          "remaining:", int((~(pos|neg)).sum()))
    print("remaining indices:", np.where(~(pos|neg))[0])
    print("ranges:", U.min(), U.max(), b.min(), b.max(), V.min(), V.max())
    print("linear contribution rank:", np.linalg.matrix_rank(V[:,pos] @ U[pos]))
