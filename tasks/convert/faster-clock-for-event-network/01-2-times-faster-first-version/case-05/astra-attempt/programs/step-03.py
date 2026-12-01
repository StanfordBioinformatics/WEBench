# WHY: Construct a six-unit network from the source's clock/counter equations,
# using algebraic phase calculations only; no network is evaluated.
import numpy as np
from math import lcm
from sympy.ntheory.modular import crt

S = W
rate = int(S["rate"][0])
p13 = int(-S["W"][0, 0])
p12 = int(-S["W"][4, 4])
phase13 = int(S["h0"][5] / S["b"][5])
phase12 = int(S["h0"][3] / S["b"][3])

coincidence_phase = int(crt(
    [p13, p12],
    [p13 - 1 - phase13, p12 - 1 - phase12]
)[0])
event_period = lcm(p13, p12)
event_phase = coincidence_phase + 1
assert event_period % rate == 0 and event_phase % rate == 0

L = event_period // rate
e_phase = event_phase // rate
count_modulus = int(-S["W"][9, 9])
P = count_modulus * L
q_phase = e_phase + (count_modulus - 1) * L
slow_modulus = int(-S["W"][14, 14])
top = slow_modulus - 1

# State order: [event timer, event pulse, delayed timer, advance pulse,
#               observable count, terminal pulse].
A = np.zeros((6, 6), dtype=np.float64)
b = np.zeros(6, dtype=np.float64)
A[0, 0], A[0, 1], b[0] = 1, -L, 1
A[1] = A[0]
b[1] = 2 - L
A[2, 2], A[2, 3], A[2, 5], b[2] = 1, -P, -P, 1
A[3] = A[2]
b[3] = 2 - 2 * P
A[4, 3], A[4, 4], A[4, 5] = 1, 1, -top
A[5] = A[4]
b[5] = 1 - top

V = np.zeros((4, 6), dtype=np.float64)
V[0, 5] = 5
V[1, 4] = 2
V[3, 1] = 2
c = np.array([0, 1, 3, -1], dtype=np.float64)
h0 = np.array([L - e_phase, 0, 3 * P - q_phase, 1, 0, 0],
              dtype=np.float64)

np.savez("/work/answer.npz", W=A, b=b, V=V, c=c, h0=h0)
np.save("/work/source_start.npy", np.asarray(S["h0"])[None, :])
candidate_start = np.zeros((1, 20), dtype=np.float64)
candidate_start[0, :6] = h0
np.save("/work/candidate_start.npy", candidate_start)
print("Design parameters:", dict(event_period=L, event_phase=e_phase,
                                 timer_period=P, timer_phase=q_phase,
                                 observable_count_top=top))
print("W =", A, "\nb =", b, "\nV =", V, "\nc =", c, "\nh0 =", h0)
