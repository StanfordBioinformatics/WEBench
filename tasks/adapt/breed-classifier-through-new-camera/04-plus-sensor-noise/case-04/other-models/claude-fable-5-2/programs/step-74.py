# WHY: Write the final answer file from the chosen candidate (cand2_vm: conv1 composed with the LMMSE camera inverse and per-unit variance matching; all other arrays identical to the source) and verify names, shapes, dtype, finiteness and magnitude. No network is run.
import numpy as np, sys
sys.path.insert(0,'/work'); import camlib
c = np.load('/work/cand2_vm.npz')
out = {k: np.asarray(c[k], dtype=np.float64) for k in camlib.NAMES}
np.savez('/work/answer.npz', **out)
a = np.load('/work/answer.npz')
print("keys match:", sorted(a.files) == sorted(camlib.NAMES), len(a.files))
for k in camlib.NAMES:
    src = np.asarray(W[k], dtype=np.float64)
    same = np.array_equal(a[k], src)
    print("%-8s shape %-18s dtype %s finite %s absmax %.4f  %s" % (k, a[k].shape, a[k].dtype, np.isfinite(a[k]).all(), np.abs(a[k]).max(), "== source" if same else "CHANGED (rel diff %.3f)" % (np.linalg.norm(a[k]-src)/np.linalg.norm(src))))
    assert a[k].shape == src.shape
print("conv1_b:", a['conv1_b'])
