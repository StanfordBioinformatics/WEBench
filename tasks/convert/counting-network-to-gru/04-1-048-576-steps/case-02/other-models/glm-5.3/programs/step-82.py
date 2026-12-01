# WHY: Fix the M unit's r-gate bias (must be -0.5*Kg so the gate fires exactly at t=2), save, and verify all weight magnitudes.
import numpy as np
d = np.load('/work/answer.npz')
W_ih, W_hh, b_ih, b_hh, V, c = d['W_ih'], d['W_hh'], d['b_ih'], d['b_hh'], d['V'], d['c']
Hn = 51
iM = 37
# M r-gate bias: pre = Kg*(sumw - T2) + b ; want pre = Kg*(sumw - T2 - 0.5)
b_ih[iM] = -0.5*120.0
# verify magnitudes
print("max|W_ih| %g  max|W_hh| %g  max|b_ih| %g  max|b_hh| %g  max|V| %g  cap %g" % (
    np.abs(W_ih).max(), np.abs(W_hh).max(), np.abs(b_ih).max(), np.abs(b_hh).max(), np.abs(V).max(), 2**20))
print("all finite:", np.isfinite(W_ih).all() and np.isfinite(W_hh).all() and np.isfinite(b_ih).all() and np.isfinite(b_hh).all() and np.isfinite(V).all() and np.isfinite(c).all())
np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("saved")
