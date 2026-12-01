# WHY: Construct weights by an algebraic clock/counter transformation, not by fitting behavior.
import numpy as np
from pathlib import Path

s = W
# Source normalized clock phases and event-counter coordinate.
B = int(2 * s["h0"][15])
C = int(s["h0"][20] / 16)
n = (40 * B + 91 * C) % 130  # CRT: n == B (mod 13), n == C (mod 10)
X = int(s["h0"][17] / 16)

# On the counter invariant:
# U = 130 X + n - 3 + 130 * 1[n <= 1].
# E = h22/8 is the terminal indicator of U's 1040-step cycle.
def clock_coordinate(x, phase):
    return 130*x + phase - 3 + 130*int(phase <= 1)

A = np.zeros((6, 6), dtype=np.float64)
b = np.zeros(6, dtype=np.float64)
V = np.zeros((4, 6), dtype=np.float64)
c = np.array([0, 2, 1, -2], dtype=np.float64)

# State order: [U, E, S, P, D, Q].
# S=h8/2, P=h16, D=h6/16, Q=h10/16.
A[0, 0], A[0, 1], b[0] = 1, -1040, 1
A[1, 0], A[1, 1], b[1] = 1, -1040, -1037
A[2, 2], A[2, 3], A[2, 5] = 1, -6, 1
A[3] = A[2]
b[3] = -5
A[4, 3] = 1
A[5, 1] = 1

V[0, 3] = 2
V[1, 4] = 5
V[3, 1] = 5

h = np.array([
    clock_coordinate(X, n), s["h0"][22]/8,
    s["h0"][8]/2, s["h0"][16],
    s["h0"][6]/16, s["h0"][10]/16
], dtype=np.float64)
np.savez("/work/answer.npz", W=A, b=b, V=V, c=c, h0=h)

# Starting states for mechanism tests, chosen before any execution.
# They vary only the two counter coordinates; the source clock phases remain unchanged.
source_inputs, target_inputs, labels = [], [], []
for x in (0, X, 7):
    for slow in (0, 5):
        hs = np.array(s["h0"], copy=True)
        hs[17] = 16*x
        hs[8] = 2*slow
        ht = np.zeros(23, dtype=np.float64)
        ht[:6] = [clock_coordinate(x, n), 0, slow, 0, 0, 0]
        source_inputs.append(hs)
        target_inputs.append(ht)
        labels.append([x, slow])
np.save("/work/source_inputs.npy", np.array(source_inputs))
np.save("/work/target_inputs.npy", np.array(target_inputs))
np.save("/work/test_labels.npy", np.array(labels))
print("CRT phase:", n)
print("Target h0:", h)
print("Test counter coordinates:", labels)

# Static event-count bound, not a recurrence execution.
T = int(s["check_steps"][0])
base_events_bound = (T + 130) // 130
E_events_bound = (X + base_events_bound) // 8
P_events_bound = E_events_bound // 6
print("Event-count bounds:", base_events_bound, E_events_bound, P_events_bound)
print("Upper bound on h9/4 before any threshold:", s["h0"][9]/4 + P_events_bound)
print("h12/4 activation threshold: 7")
print("Saved /work/answer.npz")
