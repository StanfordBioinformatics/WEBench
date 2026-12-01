# WHY: Inspect weight signs and ranks to find exact, domain-valid head reductions; no network is run.
import numpy as np
import os
os.makedirs('/work', exist_ok=True)
print("Arrays:", sorted(W.keys()))
for name in ['A', 'B']:
    U = W[name+'_fc1_w']; b = W[name+'_fc1_b']
    V = W[name+'_fc2_w']
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    neg = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "always linear:", int(pos.sum()), "always zero:", int(neg.sum()),
          "remaining:", int((~pos & ~neg).sum()))
    print("negative-weight counts:", np.unique((U < 0).sum(axis=1), return_counts=True))
    print("bias range:", b.min(), b.max())
    print("output norms for remaining:", np.linalg.norm(V[:,~pos & ~neg], axis=0))
    print("positive contribution singular values:", np.linalg.svd(V[:,pos]@U[pos], compute_uv=False))
np.savez('/work/source_weights.npz', **{k: np.array(v) for k,v in W.items()})
