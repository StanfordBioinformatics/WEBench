# WHY: Inspect head weights and biases for fine-tuning signatures; no network evaluation.
import numpy as np
from pathlib import Path

print(type(W))
print(list(W.keys()))
for name in ['fc1_w','fc1_b','fc2_w','fc2_b','attn_q']:
    a = np.asarray(W[name])
    print(name, a.shape, 'range', a.min(), a.max(), 'mean/std', a.mean(), a.std())
v = np.asarray(W['fc2_w'])
b = np.asarray(W['fc2_b'])
print("row: bias mean std norm quantiles(.05,.25,.5,.75,.95) positive_fraction")
for c in range(12):
    print(c, np.round([b[c], v[c].mean(), v[c].std(), np.linalg.norm(v[c]),
                       *np.quantile(v[c],[.05,.25,.5,.75,.95]), (v[c]>0).mean()],6))
np.savez('/work/head.npz', **{k:np.asarray(W[k]) for k in ['fc1_w','fc1_b','fc2_w','fc2_b']})
