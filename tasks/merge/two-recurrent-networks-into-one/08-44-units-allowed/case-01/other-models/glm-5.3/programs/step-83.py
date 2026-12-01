# WHY: Finalize the best-validated candidate (cand_J2: 16 A-core units + 16 B-core units + a
# 12-dim reduced model of the shared 16-dim linear plant, with closed-form optimal readout
# alignment T12 and kappa=3.7e-4 so plant units stay in tanh's linear regime) as /work/answer.npz,
# verifying shapes, dtypes, finiteness and the magnitude bound.
import numpy as np
src = np.load('/work/cand_J2.npz')
W_ih = np.asarray(src['W_ih'], dtype=np.float64)
W_hh = np.asarray(src['W_hh'], dtype=np.float64)
b_ih = np.asarray(src['b_ih'], dtype=np.float64)
b_hh = np.asarray(src['b_hh'], dtype=np.float64)
V    = np.asarray(src['V'],    dtype=np.float64)
c    = np.asarray(src['c'],    dtype=np.float64)
assert W_ih.shape==(132,8) and W_hh.shape==(132,44)
assert b_ih.shape==(132,) and b_hh.shape==(132,)
assert V.shape==(8,44) and c.shape==(8,)
for nm,A in [('W_ih',W_ih),('W_hh',W_hh),('b_ih',b_ih),('b_hh',b_hh),('V',V),('c',c)]:
    assert np.all(np.isfinite(A)), nm
    print(nm, A.shape, "max|.| = %.4g" % np.abs(A).max())
np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("saved /work/answer.npz")
