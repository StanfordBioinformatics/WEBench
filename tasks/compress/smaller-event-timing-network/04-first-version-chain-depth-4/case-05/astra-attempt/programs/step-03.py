# WHY: Construct the compression from counter invariants and CRT, using weights
# and initial-state parameters only. Also prepare a separate phase-shifted probe.
import numpy as np
from sympy.ntheory.modular import crt

N = np.load("/work/normal_form.npz")
M, z = N["W"], N["h0"]
p7, p13, p8 = int(-M[9,20]), int(-M[19,5]), int(-M[21,6])
capC, capD = int(-M[13,12]), int(-M[16,18])

# E is the one-step-delayed coincidence of reset13 and gate7.
e_phase, e_period = map(int, crt(
    [p13, p7], [1-int(z[19]), p7-int(z[9])]
))

# A counts E modulo capC, with one additional transition of latency.
a_period = capC * e_period
a_phase = e_phase + (capC-int(z[13])-1)*e_period + 1
assert 0 < a_phase < a_period

# F is the one-step-delayed coincidence of A and gate8.
f_prephase, f_period = map(int, crt(
    [a_period, p8], [a_phase, p8-1-int(z[21])]
))
f_phase = f_prephase + 1
assert 0 < f_phase < f_period

# B counts F modulo capD, again with one transition of latency.
b_period = capD * f_period
b_phase = f_phase + (capD-int(z[16])-1)*f_period + 1
assert 0 < b_phase < b_period

# Phase invariant: E, A, F, B imply phase13 = 1, 2, 3, 4.
# G requires both B and gate13, but gate13 requires phase13 = 12.
assert p13 - 1 != 4
assert all(z[i] == 0 for i in [8, 10, 1, 0, 17])
assert z[3] < -N["b"][10]

periods = [e_period, f_period, b_period]
phases = [e_phase, f_phase, b_phase]
T = np.zeros((6,6), dtype=np.float64)
b = np.zeros(6, dtype=np.float64)
h0 = np.zeros(6, dtype=np.float64)
for k, (period, phase) in enumerate(zip(periods, phases)):
    i = 2*k
    T[i:i+2, i] = 1
    T[i:i+2, i+1] = -period
    b[i:i+2] = [1, 3-period]
    h0[i] = period-1-phase

V = np.zeros((4,6), dtype=np.float64)
V[0,3] = N["V"][0,23]
V[2,1] = N["V"][2,7]
V[3,5] = N["V"][3,18]
c = np.array(W["c"], dtype=np.float64)
np.savez("/work/answer.npz", W=T, b=b, V=V, c=c, h0=h0)

# A second, independently specified input places D one event below overflow.
# This tests the B output within EXECUTE's 1,024-step window.
source_inputs = np.stack([W["h0"], W["h0"]]).astype(np.float64)
source_inputs[1,16] = 32*(capD-1)
target_inputs = np.zeros((2,25), dtype=np.float64)
target_inputs[:, :6] = h0
probe_b_phase = f_phase + 1
target_inputs[1,4] = b_period-1-probe_b_phase
np.save("/work/source_inputs.npy", source_inputs)
np.save("/work/target_inputs.npy", target_inputs)

print("Oscillator periods:", periods)
print("CRT phase parameters:", phases)
print("W:\n", T)
print("b:", b)
print("V:\n", V)
print("c:", c)
print("h0:", h0)
print("Probe target initial state:", target_inputs[1,:6])
