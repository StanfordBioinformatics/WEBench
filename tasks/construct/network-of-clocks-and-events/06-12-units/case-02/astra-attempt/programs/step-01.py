# WHY: Construct exact integer weights from analytically derived event schedules;
# this writes the network without running it or fitting its behavior.
import numpy as np
from pathlib import Path

Path("/work").mkdir(parents=True, exist_ok=True)

# Program arithmetic:
# A occurs at 19 + 88*k. G4 selects k = 5 mod 7.
a_first, a_period = 19, 88
g4_first = a_first + 5 * a_period + 1
g4_period = 7 * a_period

# G4's C3-MAX intersections have index 1 mod 9;
# its C3-ZERO intersections have index 8 mod 9.
b_first = g4_first + g4_period + 1
b_period = 9 * g4_period
e_first = g4_first + 8 * g4_period + 1
e_period = b_period

# G5 selects the fourth B, then every fifth.
g5_first = b_first + 3 * b_period + 1
g5_period = 5 * b_period

# G6 selects the sixth G5, then every sixth.
g6_first = g5_first + 5 * g5_period + 1
g6_period = 6 * g5_period

events = [
    ("D", 42, 88, 4),
    ("G6", g6_first, g6_period, 3),
    ("E", e_first, e_period, 5),
    ("G5", g5_first, g5_period, 5),
]

W = np.zeros((12, 12), dtype=np.float64)
b = np.zeros(12, dtype=np.float64)
V = np.zeros((4, 12), dtype=np.float64)
c = np.array([1, 3, 3, 1], dtype=np.float64)
h0 = np.zeros(12, dtype=np.float64)

for j, (name, first, period, amplitude) in enumerate(events):
    assert 0 < first < period
    counter, pulse = 2*j, 2*j + 1
    W[counter, counter] = 1
    W[counter, pulse] = -period
    b[counter] = 1
    W[pulse, counter] = 1
    W[pulse, pulse] = -period
    b[pulse] = 3 - period
    h0[counter] = period - 1 - first
    V[j, pulse] = amplitude

np.savez("/work/answer.npz", W=W, b=b, V=V, c=c, h0=h0)
print("Constructed /work/answer.npz")
print("Event schedules:", events)
print("h0:", h0.tolist())
