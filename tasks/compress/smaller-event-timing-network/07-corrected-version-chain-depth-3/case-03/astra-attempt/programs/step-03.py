# WHY: Construct an analytic compression using CRT clock phases and exact diagonal rescaling,
# not behavioral fitting or network execution.
import numpy as np
from sympy.ntheory.modular import crt

s = np.load("/work/source_weights.npz")
SW, sb, SV, sh = (s[k] for k in ("W", "b", "V", "h0"))

# Normalized primitive clock phases have periods 10 and 9.
# The coincidence uses the first clock's zero pulse and the second's terminal pulse,
# followed by one gate delay. CRT offsets -2 and -1 absorb that delay.
pa = int(-SW[10, 10])
pb = int(-SW[16, 16])
a0 = int(4 * sh[0])
b0 = int(sh[3] / 2)
q0, period = map(int, crt([pa, pb], [(a0 - 2) % pa, (b0 - 1) % pb]))

TW = np.zeros((8, 8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4, 8), dtype=np.float64)
th = np.zeros(8, dtype=np.float64)

# Autonomous clock: q' = ReLU(q + 1 - P*e),
# e' = ReLU(q + 1 - P*e - (P-2)).
TW[:2, :2] = [[1, -period], [1, -period]]
tb[:2] = [1, 3-period]
th[:2] = [q0, sh[6] / 16]
TV[:, 1] = 16 * SV[:, 6]

# Exact scaled copies of the three observable downstream counter pairs.
idx = np.array([9, 15, 11, 12, 2, 17])
scale = np.array([4, 0.5, 1/32, 2, 1/32, 32], dtype=np.float64)
TW[2:, 2:] = scale[:, None] * SW[np.ix_(idx, idx)] / scale[None, :]
TW[2:, 1] = scale * SW[idx, 6] * 16
tb[2:] = scale * sb[idx]
th[2:] = scale * sh[idx]
TV[:, 2:] = SV[:, idx] / scale[None, :]

# Certify that no other source units feed these retained counter pairs or outputs.
allowed = np.r_[idx, 6]
outside = np.setdiff1d(np.arange(22), allowed)
assert np.all(SW[np.ix_(idx, outside)] == 0)
assert np.all(SV[:, outside] == 0)

np.savez("/work/answer.npz", W=TW, b=tb, V=TV, c=s["c"].copy(), h0=th)
np.save("/work/source_start.npy", sh[None, :])
target_start = np.zeros((1, 22), dtype=np.float64)
target_start[0, :8] = th
np.save("/work/target_start.npy", target_start)

print("Primitive periods:", pa, pb)
print("Combined period and phase:", period, q0)
print("W:\n", TW)
print("b:", tb)
print("V:\n", TV)
print("c:", s["c"])
print("h0:", th)
print("Structural closure assertions passed.")
