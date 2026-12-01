# WHY: Construct an exact mechanism-based replacement and paired test inputs.
# This block transforms parameters and initial states; it does not run a network.
import numpy as np
from sympy.ntheory.modular import crt

S = W
sw, sv = S["W"], S["V"]
P6 = int(-sw[7, 15] * 8)
P13 = int(-sw[3, 16] * 64)
r1 = int(-sw[6, 2] * 2)
r2 = int(-sw[14, 18])
P = P6 * P13
L = P * r1 * r2

# Relative phase of the second fast event, measured from the first.
gap = int(crt([P6, P13], [P6 - 2, 0])[0])
eps_down = np.ldexp(1.0, -(gap - 2))
eps_up = np.ldexp(1.0, -(P - gap - 2))

# Coordinates: fast timer, event A, event B, long timer, event C, delayed C.
tw = np.zeros((6, 6), dtype=np.float64)
tb = np.array([-1, -3, 1, 1, -(L - 3), 0], dtype=np.float64)
tw[0, :3] = [2, -4 - eps_down, 2 + eps_up]
tw[1, :3] = [2, -3, 0]
tw[2, :3] = [-2, 0, -1]
tw[3, 3:5] = [1, -L]
tw[4, 3:5] = [1, -L]
tw[5, 4] = 1

tv = np.zeros((4, 6), dtype=np.float64)
tv[0, 1] = sv[0, 1] / 16
tv[1, 2] = sv[1, 9] / 32
tv[2, 4] = sv[2, 18] / 8
tv[3, 5] = sv[3, 4] / 32
tc = np.array(S["c"], dtype=np.float64, copy=True)

def phase_map(s):
    # Algebraic encoding of the source's canonical clock/carry coordinates.
    phase6 = int(4 * s[7])
    phase13 = int(8 * s[3])
    q = (int(crt([P6, P13], [phase6, phase13])[0]) - 1) % P

    if q == 0:
        fast = 3.0
    elif q < gap:
        fast = 1.0 - np.ldexp(1.0, q - (gap - 1))
    elif q == gap:
        fast = 0.0
    else:
        fast = 1.0 + np.ldexp(1.0, q - (P - 1))

    u = int(s[6] / 16 - r1 * s[2] / 32)
    z = int(8 * s[14] - r2 * 8 * s[18])
    middle_phase = (q - 1) % P + P * u
    long_phase = (middle_phase - 2) % (P * r1) + P * r1 * z
    return np.array([
        fast, 16 * s[1], 32 * s[9],
        (long_phase - 1) % L, 8 * s[18], 32 * s[4]
    ], dtype=np.float64)

th0 = phase_map(S["h0"])
np.savez("/work/answer.npz", W=tw, b=tb, V=tv, c=tc, h0=th0)

# Predetermined invariant-family tests: original initialization, then all
# seven first-stage counter residues with the second stage poised to carry.
source_inputs = [np.array(S["h0"], copy=True)]
for u in range(r1):
    s = np.array(S["h0"], copy=True)
    s[6] = 16 * u
    s[14] = (r2 - 1) / 8
    source_inputs.append(s)
source_inputs = np.asarray(source_inputs, dtype=np.float64)
target_inputs = np.zeros_like(source_inputs)
for i, s in enumerate(source_inputs):
    target_inputs[i, :6] = phase_map(s)

np.save("/work/source_inputs.npy", source_inputs)
np.save("/work/target_inputs.npy", target_inputs)
print("Clock periods and event separation:", P, L, gap)
print("Target W:\n", tw)
print("Target b:", tb)
print("Target V:\n", tv)
print("Target c:", tc)
print("Target h0:", th0)
print("Small dyadic reset terms:", eps_down.hex(), eps_up.hex())
print("Saved candidate and eight paired test initializations.")
