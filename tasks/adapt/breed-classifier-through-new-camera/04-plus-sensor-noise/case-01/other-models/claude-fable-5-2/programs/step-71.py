# WHY: write the final answer file (candidate f_A_w1) and verify schema, dtypes, finiteness, magnitude limits and that only conv1 differs from the source (file handling only; no network run)
import numpy as np
src = dict(np.load('/work/source.npz')); cand = dict(np.load('/work/f_A_w1.npz'))
out = {k: np.array(cand[k], dtype=np.float64) for k in src.keys()}
np.savez('/work/answer.npz', **out)
ans = dict(np.load('/work/answer.npz'))
names = ['conv1_w', 'conv1_b', 'conv2_w', 'conv2_b', 'conv3_w', 'conv3_b', 'conv4_w', 'conv4_b', 'conv5_w', 'conv5_b', 'conv6_w', 'conv6_b', 'attn_q', 'fc1_w', 'fc1_b', 'fc2_w', 'fc2_b']
assert sorted(ans.keys()) == sorted(names), sorted(ans.keys())
for k in names:
    a = ans[k]
    same = np.array_equal(a, src[k])
    print("%-8s shape %-16s dtype %s finite %s max|.| %.4f  %s" % (k, a.shape, a.dtype, np.isfinite(a).all(), np.abs(a).max(), "== source" if same else "MODIFIED"))
    assert a.shape == src[k].shape and a.dtype == np.float64 and np.isfinite(a).all() and np.abs(a).max() <= 1e6
print("conv1_w float32 round-trip max change:", np.abs(ans['conv1_w'].astype(np.float32).astype(np.float64) - ans['conv1_w']).max())
print("conv1 filter norms:", np.round(np.linalg.norm(ans['conv1_w'].reshape(32, -1), axis=1), 2))
print("conv1 bias:", np.round(ans['conv1_b'], 3))
