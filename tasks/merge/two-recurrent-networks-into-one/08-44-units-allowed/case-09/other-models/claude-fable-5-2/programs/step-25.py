# WHY: write the chosen candidate (j) as /work/answer.npz in the exact schema, and prepare fresh validation input files (sequences 8..47 of the generated set)
import numpy as np
c = np.load('/work/cand14j.npz')
ans = {k: np.ascontiguousarray(c[k], dtype=np.float64) for k in ['W_ih', 'W_hh', 'b_ih', 'b_hh', 'V', 'c']}
np.savez('/work/answer.npz', **ans)
chk = np.load('/work/answer.npz')
for k in chk.files: print(k, chk[k].shape, chk[k].dtype, 'finite', bool(np.isfinite(chk[k]).all()), 'max|.| %.4g' % np.abs(chk[k]).max())
print('nonzero units (any weight):', int((np.abs(chk['W_hh']).sum(0) + np.abs(chk['V']).sum(0) > 0).sum()))
X = np.load('/work/in_all.npy')
np.save('/work/in_v16a.npy', X[8:24]); np.save('/work/in_v16b.npy', X[24:40]); np.save('/work/in_v8c.npy', X[40:48])
print(X[8:24].shape, X[24:40].shape, X[40:48].shape)
