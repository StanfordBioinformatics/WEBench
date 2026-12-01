# WHY: Write analytically designed weights and initial state; no network is run.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
weights = np.zeros((38, 38), dtype=np.float64)
bias = np.zeros(38, dtype=np.float64)
readout = np.zeros((4, 38), dtype=np.float64)
offset = np.array([-1, 3, -3, 0], dtype=np.float64)
initial = np.zeros(38, dtype=np.float64)

# Clock block: (x, MAX, ZERO).
# x' = x + 1 - modulus*MAX
# MAX' = relu(x + 1 - modulus*MAX - (modulus-2))
# ZERO' = MAX
for base, modulus, start in [(0, 8, 5), (3, 6, 2), (6, 14, 13)]:
    x, maximum, zero = base, base + 1, base + 2
    weights[x, x] = 1
    weights[x, maximum] = -modulus
    bias[x] = 1
    weights[maximum, x] = 1
    weights[maximum, maximum] = -modulus
    bias[maximum] = 3 - modulus
    weights[zero, maximum] = 1
    initial[x] = start
    initial[maximum] = int(start == modulus - 1)
    initial[zero] = int(start == 0)

# Boolean AND with a one-step delay.
def delayed_and(destination, first, second):
    weights[destination, first] = 1
    weights[destination, second] = 1
    bias[destination] = -1

delayed_and(9, 2, 4)     # A = delayed(ZERO_C1 AND MAX_C2)
delayed_and(12, 11, 8)   # B = delayed(G4 AND ZERO_C3)
delayed_and(17, 1, 5)    # D = delayed(MAX_C1 AND ZERO_C2)
delayed_and(18, 11, 7)   # E = delayed(G4 AND MAX_C3)

# Event divider: r = s - modulus*pulse is the current modular phase.
# s' = r + input
# pulse' = relu(r + input - (modulus-1))
def divider(s, pulse, source, modulus, initial_phase):
    for destination in (s, pulse):
        weights[destination, s] = 1
        weights[destination, pulse] = -modulus
        weights[destination, source] = 1
    bias[pulse] = -(modulus - 1)
    initial[s] = initial_phase

divider(10, 11, 9, 6, 3)    # G4
divider(13, 14, 12, 7, 0)   # G5
divider(15, 16, 14, 7, 1)   # G6

readout[0, 17] = 5
readout[1, 14] = 3
readout[2, 18] = 4
readout[3, 16] = 2

np.savez("/work/answer.npz",
         W=weights, b=bias, V=readout, c=offset, h0=initial)
np.save("/work/initial.npy", initial[None, :])

print("Wrote /work/answer.npz: 38 units, units 19–37 identically zero.")
print("All tensors float64; all entries integers; largest magnitude:",
      max(np.max(np.abs(a)) for a in
          (weights, bias, readout, offset, initial)))
