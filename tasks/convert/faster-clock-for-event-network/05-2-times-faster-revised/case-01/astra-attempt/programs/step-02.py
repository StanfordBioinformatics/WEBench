# WHY: Construct a width-eight network by analytic period/phase transformation
# of the source's clock, coincidence, and counter mechanisms. No network is run.
import numpy as np
from sympy.ntheory.modular import crt
from math import gcd

S = W
A, bias, out, initial = S["W"], S["b"], S["V"], S["h0"]

# Normalized base clocks have integer phase q and one-step pulse p:
# q' = relu(q + 1 - N*p), p' = relu(q - N*p + 3 - N).
N9  = int(-A[1, 1])
N11 = int(-A[9, 9])
N7  = int(-A[13, 13])
N8  = int(-A[12, 12])
q9  = int(initial[3] / bias[3])
q11 = int(initial[2] / bias[2])
q7  = int(initial[4] / bias[4])
q8  = int(initial[18] / bias[18])

def coincidence(period_a, phase_a, period_b, phase_b):
    phase, period = crt([period_a, period_b], [phase_a, phase_b])
    return int(period), int(phase)

# A reset indicator has phase -q; the clock's p indicator has phase N-1-q.
# Each coincidence gate introduces one step of delay.
P0, gate0_phase = coincidence(N7, -q7, N8, -q8)
phase0 = gate0_phase + 1

Pd, driver_gate_phase = coincidence(N9, -q9, N11, N11 - 1 - q11)
driver_phase = driver_gate_phase + 1

# Counter normalizations: Q=32*h20, p=h0/16 and Q= h11/32, p=h10.
# For separated unit events, a modulus-K counter initially holding Q
# fires one step after event number K-Q, then every K events.
K1 = int(-A[0, 0])
counter1_initial = int(initial[20] * (A[0, 20] / A[0, 15]))
P1 = K1 * Pd
counter1_phase = driver_phase + (K1 - counter1_initial - 1) * Pd + 1
phase1 = counter1_phase + 1  # h8 is a one-step delayed scaled pulse.

K2 = int(-A[10, 10])
counter2_initial = int(initial[11] * A[10, 11])
P2 = K2 * P1
phase2 = phase1 + (K2 - counter2_initial - 1) * P1 + 1

P3, gate3_phase = coincidence(P1, counter1_phase, N7, -q7)
phase3 = gate3_phase + 1

source_periods = [P0, P1, P2, P3]
source_phases = [phase0, phase1, phase2, phase3]
assert all(0 <= ph < per for ph, per in zip(source_phases, source_periods))

# Pulse amplitudes follow directly from gate scales and output weights.
amplitudes = [
    out[0, 7] * (-bias[7]),
    out[1, 8] * A[8, 0] * A[0, 15],
    out[2, 10],
    out[3, 16] * (-bias[16]),
]
rate = int(S["rate"][0])

target_periods, target_phases = [], []
for per, ph in zip(source_periods, source_phases):
    g = gcd(rate, per)
    assert ph % g == 0
    new_per = per // g
    new_ph = ((ph // g) * pow(rate // g, -1, new_per)) % new_per
    target_periods.append(new_per)
    target_phases.append(new_ph)

TW = np.zeros((8, 8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4, 8), dtype=np.float64)
Th0 = np.zeros(8, dtype=np.float64)
for j, (per, ph, amp) in enumerate(zip(target_periods, target_phases, amplitudes)):
    q, p = 2*j, 2*j + 1
    TW[q, q], TW[q, p] = 1, -per
    TW[p, q], TW[p, p] = 1, -per
    Tb[q], Tb[p] = 1, 3-per
    Th0[q] = (per - 1 - ph) % per
    Th0[p] = float(ph == 0)
    TV[j, p] = amp

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=np.array(S["c"], dtype=np.float64), h0=Th0)
np.save("/work/source_start.npy", np.asarray(initial)[None, :])
padded_target_start = np.zeros((1, 21), dtype=np.float64)
padded_target_start[0, :8] = Th0
np.save("/work/target_start.npy", padded_target_start)

print("Algebraic source (period, phase):", list(zip(source_periods, source_phases)))
print("Re-clocked (period, phase):", list(zip(target_periods, target_phases)))
print("Pulse amplitudes:", amplitudes)
print("Target initial state:", Th0)
print("Target biases:", Tb)
