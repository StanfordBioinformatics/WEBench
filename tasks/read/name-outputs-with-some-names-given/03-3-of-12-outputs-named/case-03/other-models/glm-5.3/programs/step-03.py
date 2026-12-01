# WHY: Weight-only analysis: check if fc1 is near-diagonal/permutation-like (feature=channel),
# and see which hidden units each output unit reads. Pure linear algebra on weights.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc1w = np.asarray(W['fc1_w']); fc1b=np.asarray(W['fc1_b'])
fc2w = np.asarray(W['fc2_w']); fc2b=np.asarray(W['fc2_b'])

d = np.diag(fc1w)
off = fc1w - np.diag(d)
print("fc1 diag: mean|.|=%.3f  rownorm(diag)/rownorm(all) mean=%.3f"%(np.abs(d).mean(),
      np.mean([abs(d[i])/ (np.linalg.norm(fc1w[i])+1e-9) for i in range(128)])))
print("fc1 offdiag Fro norm %.3f vs total %.3f"%(np.linalg.norm(off), np.linalg.norm(fc1w)))
print("diag stats: >0 frac", (d>0).mean(), "min",d.min(),"max",d.max())

# column norms of fc1 (importance of g-channel), row norms
cn = np.linalg.norm(fc1w,axis=0); rn=np.linalg.norm(fc1w,axis=1)
print("fc1 col norm: min %.3f max %.3f mean %.3f"%(cn.min(),cn.max(),cn.mean()))
print("fc1 row norm: min %.3f max %.3f mean %.3f"%(rn.min(),rn.max(),rn.mean()))

# For each output unit: top hidden units by |weight|
for u in range(12):
    a=np.abs(fc2w[u]); o=np.argsort(-a)[:8]
    print(f"unit {u}: top |w| cols {[(int(c), round(float(fc2w[u,c]),3)) for c in o]}  L1={a.sum():.2f} L2={np.linalg.norm(fc2w[u]):.3f}")

# how many hidden units each output uses (|w| > 0.1*max)
for u in range(12):
    a=np.abs(fc2w[u]); print(f"unit {u}: #|w|>0.2: {(a>0.2).sum()}, >0.4:{(a>0.4).sum()}")
