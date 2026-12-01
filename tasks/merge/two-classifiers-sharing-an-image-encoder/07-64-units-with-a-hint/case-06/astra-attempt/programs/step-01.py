# WHY: Inspect only weight signs and matrix ranks to identify units that are linear on the nonnegative pooled-feature domain.
import numpy as np
print("arrays", sorted(W.keys()))
for name in ["A", "B"]:
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    positive = (U.min(axis=1) >= 0) & (b >= 0)
    negative = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "linear positive", int(positive.sum()), "always zero", int(negative.sum()),
          "other", int((~(positive|negative)).sum()))
    print("positive indices", np.flatnonzero(positive))
    print("other indices", np.flatnonzero(~(positive|negative)))
    print("ranks all/linear", np.linalg.matrix_rank(V), np.linalg.matrix_rank(V[:,positive] @ U[positive]))
    print("ranges", [(k, float(W[name+"_"+k].min()), float(W[name+"_"+k].max()))
                     for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]])
