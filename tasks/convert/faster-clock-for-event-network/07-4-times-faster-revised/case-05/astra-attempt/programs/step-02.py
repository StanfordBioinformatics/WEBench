# WHY: Construct the target from algebraic counter invariants and modular clock phases, without running either network.
import numpy as np
import json
from sympy.ntheory.modular import crt

s = np.load("/work/source_weights.npz")
w, h = s["W"], s["h0"]
rate = 4

# Canonical source coordinates:
# B: a=4*h[10], q=h[13]/8; period 9.
# C: a=16*h[7], q=16*h[14]; period 7.
# Both satisfy a'=relu(a-P*q+1), q'=relu(a-P*q+3-P).
PB, PC = int(-w[13,13]), int(-w[14,14])
phase_B = PB - 1 - int(4*h[10])
phase_C = PC - 1 - int(16*h[7])

# h[9]/16 is C's pulse delayed once.
# h[12] is the AND of that delay and B, delayed once more.
phase_0, period_0 = map(int, crt([PC, PB], [phase_C+2, phase_B+1]))

# Event counter D: a=h[5]/16, q=h[15]/4, modulus 7.
# Event counter E: a=8*h[3], q=h[2], modulus 5.
# For an event input u:
# a'=relu(a-P*q+u), q'=relu(a-P*q+u-(P-1)).
PD, PE = int(-w[15,15]), int(-w[2,2])
initial_D, initial_E = int(h[5]/16), int(8*h[3])
period_D = PD * period_0
phase_D = phase_0 + 1 + (PD-initial_D-1)*period_0
period_E = PE * period_D
phase_E = phase_D + 1 + (PE-initial_E-1)*period_D

periods = [period_0, period_E, period_D, period_E]
source_phases = [phase_0, phase_E, phase_D, phase_E+1]
target_phases = [
    (phase * pow(rate, -1, period)) % period
    for phase, period in zip(source_phases, periods)
]

# A two-unit clock has invariant:
# a in {0,...,P-1}, q = 1 iff a=P-1.
# It advances a modulo P and emits q.
tw = np.zeros((8,8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)
tv = np.zeros((4,8), dtype=np.float64)
tc = s["c"].copy()
th = np.zeros(8, dtype=np.float64)
amplitudes = [4,4,4,3]
for j, (period, phase, amplitude) in enumerate(zip(periods, target_phases, amplitudes)):
    a, q = 2*j, 2*j+1
    tw[a,a] = tw[q,a] = 1
    tw[a,q] = tw[q,q] = -period
    tb[a], tb[q] = 1, 3-period
    th[a] = period-1-phase
    th[q] = int(phase == 0)
    tv[j,q] = amplitude

np.savez("/work/answer.npz", W=tw, b=tb, V=tv, c=tc, h0=th)
design = {
    "periods": periods,
    "source_phases": source_phases,
    "target_phases": target_phases,
    "amplitudes": amplitudes
}
with open("/work/design.json", "w") as f:
    json.dump(design, f, indent=2)
print(design)
print("Target h0:", th)
print("Target b:", tb)
