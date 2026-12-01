# WHY: Derive pulse periods/phases solely from source weights and h0, then
# write three independent ReLU clocks. No EXECUTE data or trajectories are used.
import numpy as np
from math import lcm
from sympy.ntheory.modular import crt
import shutil

S = W
r = int(S["rate"][0])
pA, pB = int(-S["W"][0, 0]), int(-S["W"][4, 4])
a0 = int(S["h0"][5] / S["b"][5])
b0 = int(S["h0"][3] / S["b"][3])
base_period = lcm(pA, pB)
base_phase = int(crt([pA, pB], [pA-1-a0, pB-1-b0])[0]) + 1

m = int(-S["W"][9, 9])
q_period = m * base_period
q_phase = base_phase + (m-1) * base_period + 1

n = int(-S["W"][14, 14])
# The second event counter increments by 8 per normalized q pulse.
q_scale = 16
counter_increment = S["W"][18, 9] / q_scale
initial_count = int(S["h0"][18] / counter_increment)
f_period = n * q_period
f_phase = q_phase + (n-initial_count-1) * q_period + 1

pC = int(-S["W"][12, 12])
c0 = int(S["h0"][19] / S["b"][19])
wrap_phase = (-c0) % pC
d_period = lcm(q_period, pC)
d_phase = int(crt([q_period, pC], [q_phase, wrap_phase])[0]) + 1
assert d_phase >= q_phase + 1

assert q_period % r == 0 and q_phase % r != 0
periods = np.array([base_period, f_period, d_period], dtype=np.int64)
phases = np.array([base_phase, f_phase, d_phase], dtype=np.int64)
assert np.all(periods % r == 0) and np.all(phases % r == 0)
periods //= r
phases //= r

# For each pair (x,p): x'=relu(x-P*p+1), p'=relu(x-P*p+2-P).
# On x in {1,...,P}, p=1 exactly at x=P, so pulses recur every P steps.
A = np.zeros((6, 6), dtype=np.float64)
b = np.zeros(6, dtype=np.float64)
h0 = np.zeros(6, dtype=np.float64)
for k, (P, phi) in enumerate(zip(periods, phases)):
    i = 2*k
    A[i, i], A[i, i+1] = 1, -int(P)
    A[i+1] = A[i]
    b[i], b[i+1] = 1, 2-int(P)
    h0[i] = int(P-phi)

V = np.zeros((4, 6), dtype=np.float64)
V[0, 3] = 5
V[1, 5] = 2
V[3, 1] = 2
c = np.array([0, 1, 3, -1], dtype=np.float64)

shutil.copyfile("/work/answer.npz", "/work/superseded_timer.npz")
np.savez("/work/answer.npz", W=A, b=b, V=V, c=c, h0=h0)
start = np.zeros((1, 20), dtype=np.float64)
start[0, :6] = h0
np.save("/work/candidate_start.npy", start)
print("Pulse periods [output 3, output 0, output 1]:", periods)
print("Pulse phases  [output 3, output 0, output 1]:", phases)
print("h0:", h0)
print("W:", A, "\nb:", b, "\nV:", V, "\nc:", c)
