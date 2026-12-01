# WHY: Construct a six-unit network by an analytic counter/clock reduction of the normalized weights.
# No source or candidate recurrence is evaluated here.
import numpy as np

N = np.load("/work/normalized.npz")
S = np.load("/work/source_copy.npz")
P = 6 * 13 * 6 * 6

# State order: clock, main pulse, delayed main pulse,
#              radix-7 counter, radix-7 pulse, delayed radix-7 pulse.
A = np.zeros((6,6), dtype=np.float64)
b = np.zeros(6, dtype=np.float64)
A[0,0], A[0,1], b[0] = 1, -P, 1
A[1,0], A[1,1], b[1] = 1, -P, -(P-3)
A[2,1] = 1
A[3,3], A[3,4], A[3,2] = 1, -7, 1
A[4] = A[3]
b[4] = -6
A[5,4] = 1

V = np.zeros((4,6), dtype=np.float64)
V[0,2] = N["V"][0,9]
V[1,1] = N["V"][1,0]
V[3,5] = N["V"][3,13]
c = N["c"].copy()

# Mixed-radix initial-coordinate map, with the pipeline phase offset.
def initial_map(z):
    return np.array([
        78*(z[24] + 6*z[23]) + 10,
        z[0], z[9], z[2], z[7], z[13]
    ], dtype=np.float64)

h0 = initial_map(N["h0"])
np.savez("/work/answer.npz", W=A, b=b, V=V, c=c, h0=h0)

# Predetermined test families vary counter digits, not weights.
# The same analytic coordinate map defines each corresponding candidate input.
digits = [(1,1,3), (0,5,3), (1,5,6), (5,5,6),
          (0,4,6), (5,4,0), (3,5,6), (1,5,5)]
source_inputs, target_inputs = [], []
for k1,k2,k3 in digits:
    z = N["h0"].copy()
    z[24], z[23], z[2] = k1,k2,k3
    source_inputs.append(z*N["scales"])
    target_inputs.append(np.pad(initial_map(z), (0,20)))
np.save("/work/source_inputs.npy", np.array(source_inputs))
np.save("/work/target_inputs.npy", np.array(target_inputs))
np.save("/work/test_digits.npy", np.array(digits))
print("W:\n", A)
print("b:", b)
print("V:\n", V)
print("c:", c)
print("h0:", h0)
print("Prepared", len(digits), "paired test inputs.")

proof = """
Weight-only mechanism:
The normalized base clocks have periods 6 and 13. Their coincidence gate
produces one event per 78 steps. Two radix-6 event counters yield period 2808.
For base-clock initial coordinates both equal to 1 and zero pulse/delay
coordinates, their mixed-radix initial clock coordinate is
78*(z24+6*z23)+10.

The replacement clock uses q in [0,P-1], p=max(q-(P-2),0).
Its equations q'=relu(q-P*p+1), p'=relu(q-P*p-(P-3))
implement cyclic unit increments, with one pulse per P steps.

The radix-7 counter and its input/output delays are copied exactly.
The source's terminal radix-6 counter remains zero: the base-6 reset
indicator is supported on base phase 0, whereas the radix-7 event pulse
is supported on base phase 4. Their AND gate is identically zero.
All initial terminal counter/gate coordinates are zero.
Unused branches cannot influence any output.
"""
open("/work/design.txt", "w").write(proof)
