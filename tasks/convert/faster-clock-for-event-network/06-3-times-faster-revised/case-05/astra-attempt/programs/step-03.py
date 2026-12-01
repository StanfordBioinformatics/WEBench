# WHY: Construct the target analytically from counter periods, gate delays, and CRT;
# no network recurrence or output trajectory is evaluated.
import numpy as np
from sympy.ntheory.modular import crt

S = np.load("/work/source_weights.npz")
A, b, h = S["W"], S["b"], S["h0"]
r = int(S["rate"][0])

def root_period_phase(counter, pulse, counter_scale, pulse_scale):
    # Normalized root: x' = relu(x + 1 - P*p).
    assert A[counter, counter] == 1
    assert b[counter] == counter_scale
    P = int(-A[counter, pulse] * pulse_scale / counter_scale)
    x0 = int(h[counter] / counter_scale)
    assert h[counter] == x0 * counter_scale
    assert h[pulse] == 0 and 0 <= x0 < P-1
    return P, (P - 1 - x0) % P

P7, a7 = root_period_phase(11, 5, 1/8, 32)
P11, a11 = root_period_phase(2, 9, 2, 32)
P8, a8 = root_period_phase(14, 12, 8, 1/8)

# Unit 13: coincidence of the 7-clock pulse and delayed 11-clock pulse,
# followed by one update of gate delay.
g13, Pg = crt([P7, P11], [(a7+1) % P7, (a11+2) % P11])
g13, Pg = int(g13), int(Pg)

# Unit 10 adds one delay; its other input is aligned by construction.
assert g13 % P7 == (a7+1) % P7
phase_out1 = (g13 + 1) % Pg

# Units 4/8 divide unit 13's events by seven, starting with count one.
N2 = int(-A[4,8] * (1/4) / 16)
k2 = int(h[4] / 16)
P_out2 = N2 * Pg
phase_out2 = g13 + 1 + (N2-k2-1)*Pg
assert 0 <= phase_out2 < P_out2

# Unit 1: coincidence with the delayed 8-clock pulse, plus gate delay.
phase_out0, P_out0 = crt(
    [P_out2, P8], [(phase_out2+1) % P_out2, (a8+2) % P8]
)
phase_out0, P_out0 = int(phase_out0), int(P_out0)

# Units 16/19 divide unit 1's events by seven, starting with count two.
N3 = int(-A[16,19] * 4 / (1/8))
k3 = int(h[16] / (1/8))
P_out3 = N3 * P_out0
phase_out3 = phase_out0 + 1 + (N3-k3-1)*P_out0
assert 0 <= phase_out3 < P_out3

periods = [P_out0, Pg, P_out2, P_out3]
source_phases = [phase_out0, phase_out1, phase_out2, phase_out3]
target_phases = [(a * pow(r, -1, P)) % P for P,a in zip(periods,source_phases)]
amplitudes = [
    float(S["V"][0,1] * 8),
    float(S["V"][1,10] * 4),
    float(S["V"][2,8] * (1/4)),
    float(S["V"][3,19] * 4),
]

# Invariant: x in {0,...,P-1}, p = max(x-(P-2),0).
# These weights implement x -> (x+1) mod P, with p marking x=P-1.
TW = np.zeros((8,8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4,8), dtype=np.float64)
Th = np.zeros(8, dtype=np.float64)
for j, (P, a, amp) in enumerate(zip(periods,target_phases,amplitudes)):
    q, p = 2*j, 2*j+1
    TW[q,q], TW[q,p] = 1, -P
    TW[p,q], TW[p,p] = 1, -P
    Tb[q], Tb[p] = 1, 3-P
    Th[q] = (P-1-a) % P
    Th[p] = int(a == 0)
    TV[j,p] = amp

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=np.array(S["c"], dtype=np.float64), h0=Th)
np.save("/work/source_initial.npy", h[None,:])
padded = np.zeros((1,21), dtype=np.float64)
padded[0,:8] = Th
np.save("/work/target_initial.npy", padded)
np.savez("/work/design_metadata.npz", periods=periods,
         source_phases=source_phases, target_phases=target_phases)
print("Periods:", periods)
print("Source phase parameters:", source_phases)
print("Target phase parameters:", target_phases)
print("Pulse amplitudes:", amplitudes)
print("Target h0:", Th)
print("Saved /work/answer.npz")
