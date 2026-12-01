# WHY: Perform an exact coordinate transformation of the weights, then write
# a six-unit design derived from clock and counter identities—not fitted behavior.
import numpy as np
import sympy as sp
from sympy.ntheory.modular import crt

names = ["r13", "e13", "p13", "r14", "e14", "p14",
         "a", "u8", "e8", "u7", "e7", "d", "u6", "e6"]
idx = [13, 10, 5, 15, 12, 6, 0, 7, 4, 18, 11, 2, 17, 19]
scales = [4, 4, sp.Rational(1,8), 8, sp.Rational(1,16),
          sp.Rational(1,32), sp.Rational(1,2), sp.Rational(1,8),
          sp.Rational(1,32), 8, 4, sp.Rational(1,8), 32, sp.Rational(1,2)]
S = sp.diag(*scales)
SW = sp.Matrix(W["W"])
Sb = sp.Matrix(W["b"])
SV = sp.Matrix(W["V"])
Sh = sp.Matrix(W["h0"])
outside = sorted(set(range(21)) - set(idx))
assert SW.extract(idx, outside) == sp.zeros(len(idx), len(outside))
assert SV.extract(range(4), outside) == sp.zeros(4, len(outside))

# Binary floats in the source are exact rationals.
rational = lambda M: M.applyfunc(lambda x: sp.Rational(float(x)))
NW = S * rational(SW.extract(idx, idx)) * S.inv()
Nb = S * rational(Sb.extract(idx, [0]))
NV = rational(SV.extract(range(4), idx)) * S.inv()
Nh = S * rational(Sh.extract(idx, [0]))
symbols = sp.Matrix(sp.symbols(" ".join(names)))
print("Normalized source equations (ReLU applied to each RHS):")
for name, rhs in zip(names, NW * symbols + Nb):
    print(f"{name}' = relu({rhs})")
print("Normalized initial coordinates:", list(zip(names, Nh)))
print("Normalized readout:", NV * symbols + rational(sp.Matrix(W["c"])))

# Clock invariant: r in {0,...,P-1}, e=1 iff r=P-1,
# p=1 iff r=0. The joint CRT clock has period 13*14.
# a is the joint-reset pulse delayed once, so its target clock
# phase is CRT(r13,r14)-2 modulo the joint period.
joint_phase, period = crt([13, 14], [int(Nh[0]), int(Nh[3])])
period = int(period)
phase0 = int((joint_phase - 2) % period)
assert period == 182

# State order: joint ramp, joint pulse, count8, pulse8, count7, pulse7.
TW = np.zeros((6, 6), dtype=np.float64)
Tb = np.array([1, -(period-3), 0, -7, 0, -6], dtype=np.float64)
TW[0, [0,1]] = [1, -period]
TW[1, [0,1]] = [1, -period]
TW[2, [1,2,3]] = [1, 1, -8]
TW[3, [1,2,3]] = [1, 1, -8]
TW[4, [3,4,5]] = [1, 1, -7]
TW[5, [3,4,5]] = [1, 1, -7]

TV = np.zeros((4, 6), dtype=np.float64)
TV[0, 1] = 4
TV[1, 3] = 1
TV[3, 5] = 5
Tc = np.array([1, 0, 1, 2], dtype=np.float64)
Th = np.array([phase0, Nh[6], Nh[7], Nh[8], Nh[9], Nh[10]],
              dtype=np.float64)

# For every valid M-counter state and binary input x, its next pulse <= x.
# Thus e7 is supported three steps after p13, whereas d requires their
# simultaneous presence. A period-13 reset pulse never overlaps its
# three-step shift. Initial pulse zeros cover the beginning of the run.
# Consequently d=0; the initialized count6 stays below threshold, e6=0.

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV, c=Tc, h0=Th)
np.save("/work/source_start.npy", np.asarray(W["h0"])[None, :])
target_input = np.zeros((1, 21), dtype=np.float64)
target_input[0, :6] = Th
np.save("/work/target_start.npy", target_input)
np.savez("/work/source_weights_copy.npz",
         **{k: np.asarray(W[k]) for k in ["W", "b", "V", "c", "h0"]})
print("Target W:\n", TW)
print("Target b:", Tb)
print("Target V:\n", TV)
print("Target c:", Tc)
print("Target h0:", Th)
