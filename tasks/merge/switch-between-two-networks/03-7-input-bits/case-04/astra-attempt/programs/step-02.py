# WHY: Construct the merged weights analytically and certify routing with whole-slice bounds, without evaluating a network.
import os
import numpy as np

Lw = np.array(W["left_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
Lo = np.array(W["left_Wo"], dtype=np.float64, copy=True)
Lc = np.array(W["left_bo"], dtype=np.float64, copy=True)
Rw = np.array(W["right_W1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
Ro = np.array(W["right_Wo"], dtype=np.float64, copy=True)
Rc = np.array(W["right_bo"], dtype=np.float64, copy=True)

selector = float(np.asarray(W["selector_bit"]).item())
s = int(selector)
assert selector == s
d, hL = Lw.shape
hR = Rw.shape[1]
assert 0 <= s < d
other = np.arange(d) != s

# Exact affine maxima over the inactive Boolean slices.
upper_L = Lb + Lw[s] + np.maximum(Lw[other], 0.0).sum(axis=0)
upper_R = Rb + np.maximum(Rw[other], 0.0).sum(axis=0)
gate_L = np.maximum(0.0, np.ceil(upper_L) + 1.0)
gate_R = np.maximum(0.0, np.ceil(upper_R) + 1.0)

W1 = np.concatenate((Lw, Rw), axis=1)
W1[s, :hL] -= gate_L
W1[s, hL:] += gate_R
b1 = np.concatenate((Lb, Rb - gate_R))
Wo = np.concatenate((Lo, Ro), axis=0)
bo = Lc.copy()
skip = np.zeros((d, 1), dtype=np.float64)
skip[s] = Rc - Lc

# Verify active-slice affine coefficients, not input-specific activations.
assert np.array_equal(W1[other, :hL], Lw[other])
assert np.array_equal(b1[:hL], Lb)
assert np.array_equal(W1[other, hL:], Rw[other])
assert np.array_equal(b1[hL:] + W1[s, hL:], Rb + Rw[s])
assert np.array_equal(bo + skip[s], Rc)

off_L = b1[:hL] + W1[s, :hL] + np.maximum(W1[other, :hL], 0.0).sum(axis=0)
off_R = b1[hL:] + np.maximum(W1[other, hL:], 0.0).sum(axis=0)
assert np.all(off_L <= -1.0)
assert np.all(off_R <= -1.0)

tensors = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
expected = dict(W1=(7, 12), b1=(12,), Wo=(12, 1), bo=(1,), skip=(7, 1))
for name, a in tensors.items():
    assert a.shape == expected[name]
    assert a.dtype == np.float64
    assert np.all(np.isfinite(a))

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **tensors)
print("Left gate offsets:", gate_L)
print("Right gate offsets:", gate_R)
print("Left inactive-slice upper bounds:", off_L)
print("Right inactive-slice upper bounds:", off_R)
print("Active-slice coefficient checks passed.")
print("All source and target coefficients are quarter-integers:",
      all(np.all(a * 4 == np.rint(a * 4))
          for a in [Lw, Lb, Lo, Lc, Rw, Rb, Ro, Rc, *tensors.values()]))
print("Saved /work/answer.npz")
