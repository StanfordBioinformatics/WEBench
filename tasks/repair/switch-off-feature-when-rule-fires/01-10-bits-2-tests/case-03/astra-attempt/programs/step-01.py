# WHY: Inspect supplied weight tensors to identify their algebraic structure; no network is evaluated.
import numpy as np
np.set_printoptions(precision=10, suppress=True, linewidth=160)
print("Keys:", list(W.keys()))
for k in W:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
