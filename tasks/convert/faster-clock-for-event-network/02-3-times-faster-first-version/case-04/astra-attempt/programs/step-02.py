# WHY: Normalize the source weights, derive clock parameters algebraically,
# and write an eight-unit design. This does not evaluate network activations.
import numpy as np
from sympy.ntheory.modular import solve_congruence

scales = np.array([
    1/32, 2, 1/32, 1/32, 8, 1/2, 2, 1/8,
    1/4, 16, 32, 1/4, 2, 1/4, 16, 8
], dtype=np.float64)
A = scales[:, None] * W["W"] / scales[None, :]
B = scales * W["b"]
C = W["V"] / scales[None, :]
initial = scales * W["h0"]

names = ["a", "ea", "eb", "zb", "zc", "u", "carry7", "q",
         "v", "unused", "d", "za", "bclock", "carry5", "ec", "cclock"]
for i, name in enumerate(names):
    terms = [(names[j], float(A[i,j])) for j in np.flatnonzero(A[i])]
    print(name, terms, "bias", B[i], "initial coordinate", initial[i])
print("Normalized readout:", C)

# Periods and offsets are parameters of the modular-clock mechanism.
pa, pb, pc = int(-A[0,11]), int(-A[12,3]), int(-A[15,4])
m7, m5 = int(-A[5,6]), int(-A[8,13])
a0, b0, c0 = map(int, initial[[0,12,15]])
u0, v0 = map(int, initial[[5,8]])

bc = solve_congruence((-b0, pb), (-c0, pc))
phase_d, period_d = int(bc[0]) + 1, int(bc[1])
phase_7 = phase_d + (m7 - 1 - u0)*period_d + 1
period_7 = m7*period_d
phase_5 = phase_7 + (m5 - 1 - v0)*period_7 + 1
period_5 = m5*period_7
aq = solve_congruence((1-a0, pa), (phase_5+1, period_5))
phase_q, period_q = map(int, aq)

periods = [period_d, period_q, period_5, period_7]
source_phases = [phase_d, phase_q, phase_5, phase_7]
rate = int(W["rate"][0])
target_phases = [(p * pow(rate, -1, m)) % m
                 for p, m in zip(source_phases, periods)]
print("Output periods:", periods)
print("Source phase parameters:", source_phases)
print("Re-clocked phase parameters:", target_phases)

# A two-unit period-P clock:
# x' = relu(x-P*z+1), z' = relu(x-P*z+3-P).
# On its integer invariant cycle, z is a one-step pulse at x=P-1.
TW = np.zeros((8,8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4,8), dtype=np.float64)
Th0 = np.zeros(8, dtype=np.float64)
for j, (period, phase, amplitude) in enumerate(
        zip(periods, target_phases, [5, 1, 5, 1])):
    i = 2*j
    TW[i:i+2, i] = 1
    TW[i:i+2, i+1] = -period
    Tb[i:i+2] = [1, 3-period]
    Th0[i] = (period-1-phase) % period
    Th0[i+1] = float(phase == 0)
    TV[j, i+1] = amplitude

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=np.array(W["c"], dtype=np.float64), h0=Th0)
np.save("/work/source_start.npy", np.array(W["h0"])[None,:])
padded = np.zeros((1,16), dtype=np.float64)
padded[0,:8] = Th0
np.save("/work/target_start.npy", padded)
print("Target initial state:", Th0)
