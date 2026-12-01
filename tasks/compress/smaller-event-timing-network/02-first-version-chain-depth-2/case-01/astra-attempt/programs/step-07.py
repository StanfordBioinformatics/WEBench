# WHY: Replace the misread mechanism with two integer clocks and one shared
# carry delay, derived from the verified sparse weights and phase invariants.
# No network is evaluated.
import numpy as np
import shutil
from sympy.ntheory.modular import crt

shutil.copyfile("/work/answer.npz", "/work/candidate_initial.npz")
sw, sv = W["W"], W["V"]
P6 = int(-sw[7, 15] * 8)
P13 = int(-sw[3, 16] * 64)
r1 = int(-sw[6, 2] * 2)
r2 = int(-sw[14, 18])
P = P6 * P13
L = P * r1 * r2

# Coordinates: fast ramp, fast event, long ramp, long event, delayed long event, zero.
tw = np.zeros((6, 6), dtype=np.float64)
tw[0, 0:2] = [1, -P]
tw[1, 0:2] = [1, -P]
tw[2, 2:4] = [1, -L]
tw[3, 2:4] = [1, -L]
tw[4, 3] = 1
tb = np.array([1, -(P - 3), 1, -(L - 3), 0, 0], dtype=np.float64)

tv = np.zeros((4, 6), dtype=np.float64)
tv[0, 1] = sv[0, 1] / 16
tv[1, 4] = sv[1, 9] / 8
tv[2, 3] = sv[2, 18] / 8
tv[3, 4] = sv[3, 4] / 32
tc = np.array(W["c"], dtype=np.float64, copy=True)

def phase_map(s):
    q = (int(crt([P6, P13], [int(4*s[7]), int(8*s[3])])[0]) - 1) % P
    u = int(s[6]/16 - r1*s[2]/32)
    z = int(8*s[14] - r2*8*s[18])
    middle_phase = (q - 1) % P + P*u
    long_phase = (middle_phase - 2) % (P*r1) + P*r1*z
    return np.array([
        (q - 1) % P, 16*s[1],
        (long_phase - 1) % L, 8*s[18],
        32*s[4], 0
    ], dtype=np.float64)

th0 = phase_map(W["h0"])
np.savez("/work/answer.npz", W=tw, b=tb, V=tv, c=tc, h0=th0)

source_inputs = np.load("/work/source_inputs.npy")
target_inputs = np.zeros_like(source_inputs)
for i, s in enumerate(source_inputs):
    target_inputs[i, :6] = phase_map(s)
np.save("/work/target_inputs.npy", target_inputs)

print("W:\n", tw)
print("b:", tb)
print("V:\n", tv)
print("c:", tc)
print("h0:", th0)
print("All submitted entries are integers:",
      all(np.all(a == np.rint(a)) for a in [tw, tb, tv, tc, th0]))
