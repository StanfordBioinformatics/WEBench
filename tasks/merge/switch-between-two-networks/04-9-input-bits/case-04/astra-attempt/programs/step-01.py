# WHY: Inspect the supplied weights and derive whole-domain preactivation upper bounds without running either network.
import numpy as np

print("Available arrays:", sorted(W.keys()))
s = int(np.asarray(W["selector_bit"]).item())
print("Selector index:", s)
for side in ("left", "right"):
    A = np.asarray(W[f"{side}_W1"])
    b = np.asarray(W[f"{side}_b1"])
    v = np.asarray(W[f"{side}_Wo"])
    c = np.asarray(W[f"{side}_bo"])
    assert A.shape == (9, 8) and 0 <= s < 9
    assert all(np.all(np.isfinite(t)) for t in (A, b, v, c))
    other = np.arange(9) != s
    inactive_selector = 1 if side == "left" else 0
    upper = b + inactive_selector * A[s] + np.maximum(A[other], 0).sum(axis=0)
    print(side, "weight magnitude:", max(np.max(np.abs(t)) for t in (A, b, v, c)))
    print(side, "inactive-slice upper bounds:", upper)
    print(side, "output bias:", c)
