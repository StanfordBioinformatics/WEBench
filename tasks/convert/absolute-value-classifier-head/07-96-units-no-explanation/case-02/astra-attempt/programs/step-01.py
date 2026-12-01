# WHY: Inspect weight structure and certify constant-sign ReLU units over the entire input box.
import numpy as np
import os
os.makedirs('/work', exist_ok=True)
print("arrays:", [(k, np.asarray(v).shape) for k, v in W.items()])
S, b, A, c = (np.asarray(W[k]) for k in ['src_W','src_b','src_A','src_c'])
lo, hi = np.asarray(W['box_lo']), np.asarray(W['box_hi'])
lb = np.maximum(S,0) @ lo + np.minimum(S,0) @ hi + b
ub = np.maximum(S,0) @ hi + np.minimum(S,0) @ lo + b
print("box coordinate ranges:", lo.min(), lo.max(), hi.min(), hi.max())
print("box signs: on/off/cross:", np.sum(lb>=0), np.sum(ub<=0), np.sum((lb<0)&(ub>0)))
print("on indices",np.flatnonzero(lb>=0))
print("off indices",np.flatnonzero(ub<=0))
for name, x in [('W-row norms',np.linalg.norm(S,axis=1)),('A-column norms',np.linalg.norm(A,axis=0)),('bias',b),('lower',lb),('upper',ub)]:
    print(name, np.quantile(x,[0,.1,.25,.5,.75,.9,1]))
print("singular W",np.linalg.svd(S,compute_uv=False))
print("singular A",np.linalg.svd(A,compute_uv=False))
np.savez('/work/weight_analysis.npz', lb=lb, ub=ub)
