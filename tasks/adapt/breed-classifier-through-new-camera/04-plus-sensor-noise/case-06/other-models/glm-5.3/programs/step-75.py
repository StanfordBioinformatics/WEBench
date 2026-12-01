# WHY: Score pass 28 and finalize cand_eq0 as /work/answer.npz with a format self-check.
import numpy as np
gt = np.load('/work/gtE_idx.npy')
d = np.load('/work/pass_28.npz')
for k in ['cand_eq0','final']:
    pr = np.argmax(d[f'{k}__outputs'],1)
    print(k, "agree:", (pr==gt[:8]).sum(), "/8 | pred:", pr, "| gt:", gt[:8])
# copy the selected candidate to answer.npz
d0 = np.load('/work/cand_eq0.npz')
np.savez('/work/answer.npz', **{k: np.asarray(d0[k], dtype=np.float64) for k in d0.files})
print("\nanswer.npz written from cand_eq0; arrays:", sorted(np.load('/work/answer.npz').files))
a = np.load('/work/answer.npz')
for k in sorted(a.files):
    v = a[k]
    print(k, v.shape, v.dtype, "finite:", np.isfinite(v).all(), "absmax %.3f" % np.abs(v).max())
