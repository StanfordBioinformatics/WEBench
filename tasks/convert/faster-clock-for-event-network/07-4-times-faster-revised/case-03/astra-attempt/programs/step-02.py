# WHY: Verify a coefficient-level circuit decomposition, derive modular clock
# phases analytically, and write the resulting eight-unit network. No rollout.
import numpy as np
from sympy.ntheory.modular import crt

src = W
names = ["A", "Az", "Ar", "B", "Bz", "Br", "C", "Cz", "Cr",
         "E", "D", "Dz", "F", "Fdelay", "Q", "Qz"]
perm = np.array([3, 13, 10, 14, 2, 8, 11, 1, 5, 12, 7, 15, 0, 6, 4, 9])
scale = np.array([8, 16, 4, 1/16, 2, 8, 1/2, 1, 1/16,
                  2, 1/2, 1/16, 4, 4, 1, 4], dtype=np.float64)
N = np.asarray(src["W"])[np.ix_(perm, perm)] * scale[None, :] / scale[:, None]
d = np.asarray(src["b"])[perm] / scale
U = np.asarray(src["V"])[:, perm] * scale[None, :]
q0 = np.asarray(src["h0"])[perm] / scale

spec = [
    ({"A": 1, "Az": -11}, 1),
    ({"A": 1, "Az": -11}, -8),
    ({"A": -1, "Az": 11}, 0),
    ({"B": 1, "Bz": -7}, 1),
    ({"B": 1, "Bz": -7}, -4),
    ({"B": -1, "Bz": 7}, 0),
    ({"C": 1, "Cz": -9}, 1),
    ({"C": 1, "Cz": -9}, -6),
    ({"C": -1, "Cz": 9}, 0),
    ({"Bz": 1, "Ar": 1}, -1),
    ({"D": 1, "E": 1, "Dz": -7}, 0),
    ({"D": 1, "E": 1, "Dz": -7}, -6),
    ({"Cr": 1, "Dz": 1}, -1),
    ({"F": 1}, 0),
    ({"Q": 1, "F": 1, "Qz": -5}, 0),
    ({"Q": 1, "F": 1, "Qz": -5}, -4),
]
expected_N = np.zeros((16, 16))
expected_d = np.zeros(16)
for i, (terms, bias) in enumerate(spec):
    for name, coeff in terms.items():
        expected_N[i, names.index(name)] = coeff
    expected_d[i] = bias
assert np.array_equal(N, expected_N)
assert np.array_equal(d, expected_d)
expected_U = np.zeros((4, 16))
for j, name, gain in [(0, "E", 5), (1, "Fdelay", 2),
                      (2, "F", 2), (3, "Br", 8)]:
    expected_U[j, names.index(name)] = gain
assert np.array_equal(U, expected_U)
assert np.array_equal(q0, [4,0,0,1,0,0,3,0,0,0,1,0,0,0,3,0])

print("Coefficient decomposition verified.")
for name, (terms, bias) in zip(names, spec):
    print(name, "next = relu(", terms, "; bias", bias, ")")
print("Normalized supplied initial state:", dict(zip(names, q0)))

# Generic clock invariant:
# x in {0,...,P-1}, z=1[x=P-1];
# x'=[x+1-P*z]+, z'=[x-(P-3)-P*z]+ advances phase modulo P.
# Its reset gate [-x+P*z]+ is a one-step-delayed overflow indicator.
pa, pb, pc = int(-N[0,1]), int(-N[3,4]), int(-N[6,7])
phi_a, phi_b, phi_c = map(int, q0[[0,3,6]])
counter_mod, counter_initial = int(-N[10,11]), int(q0[10])

# E is AND(Bz, Ar) with one step of gate delay.
e_res, e_period = map(int, crt([pa, pb],
                              [(1-phi_a) % pa, (-phi_b) % pb]))

# D counts E events. Dz marks every counter_mod-th increment,
# accounting for the supplied initial count and the counter's one-step delay.
dz_period = counter_mod * e_period
dz_res = (e_res + 1 +
          (counter_mod-counter_initial-1) * e_period) % dz_period

# F is AND(Cr, Dz) with one step of gate delay; Fdelay adds one more.
f_res, f_period = map(int, crt([pc, dz_period],
                              [(1-phi_c) % pc, (dz_res+1) % dz_period]))
periods = np.array([e_period, f_period, f_period, pb], dtype=np.int64)
source_residues = np.array(
    [e_res, (f_res+1) % f_period, f_res, (-phi_b) % pb], dtype=np.int64)

rate = int(np.asarray(src["rate"])[0])
target_residues = np.array(
    [(int(a)*pow(rate, -1, int(p))) % int(p)
     for a, p in zip(source_residues, periods)], dtype=np.int64)

Wt = np.zeros((8,8), dtype=np.float64)
bt = np.zeros(8, dtype=np.float64)
Vt = np.zeros((4,8), dtype=np.float64)
ct = np.asarray(src["c"], dtype=np.float64).copy()
ht = np.zeros(8, dtype=np.float64)
gains = [5,2,2,8]
for j, (period, residue, gain) in enumerate(zip(periods, target_residues, gains)):
    p, a = int(period), int(residue)
    i = 2*j
    Wt[i:i+2, i:i+2] = [[1, -p], [1, -p]]
    bt[i:i+2] = [1, 3-p]
    ht[i] = (p-1-a) % p
    ht[i+1] = float(ht[i] == p-1)
    Vt[j, i+1] = gain

np.savez("/work/answer.npz", W=Wt, b=bt, V=Vt, c=ct, h0=ht)
np.savez("/work/clock_design.npz", periods=periods,
         source_residues=source_residues, target_residues=target_residues)
np.save("/work/source_start.npy", np.asarray(src["h0"])[None, :])
target_start = np.zeros((1,16), dtype=np.float64)
target_start[0,:8] = ht
np.save("/work/target_start.npy", target_start)

print("Output periods:", periods)
print("Source event residues:", source_residues)
print("Target event residues:", target_residues)
print("Target initial state:", ht)
print("Saved /work/answer.npz")
