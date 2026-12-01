# WHY: Construct an exact clock-based reduction from the source recurrence equations;
# no network is evaluated here.
import numpy as np
from sympy.ntheory.modular import crt

S, sb, sv, sc, sh = (np.asarray(W[k]) for k in ("W", "b", "V", "c", "h0"))

# Normalized source coordinates:
# A=4*h[3], a=2*h[10]: A'=[A+1-13*a]+, a'=[A+1-13*a-11]+.
# B=2*h[9], b=32*h[11]: B'=[B+1-14*b]+, b'=[B+1-14*b-12]+.
# E=h[4]/16: E'=[a+b-1]+.
# C=4*h[0], z=32*h[7]: C'=[C+E-8*z]+, z'=[C+E-8*z-7]+.
# D=h[2]/4: D'=z.
P_A = int(-4*S[3,10]/2)
P_B = int(-2*S[9,11]/32)
count_modulus = int(-4*S[0,7]/32)
assert (P_A, P_B, count_modulus) == (13, 14, 8)
assert 4*sb[3] == 1 and 2*sb[9] == 1
assert 2*sb[10] == 3-P_A and 32*sb[11] == 3-P_B

A0, B0 = int(4*sh[3]), int(2*sh[9])
coincidence_phase, coincidence_period = crt(
    [P_A, P_B], [P_A-1-A0, P_B-1-B0])
coincidence_phase, coincidence_period = int(coincidence_phase), int(coincidence_period)

# E has one stage of delay; z has one additional stage after the eighth E.
E_phase = coincidence_phase + 1
z_period = count_modulus * coincidence_period
z_phase = E_phase + (count_modulus-1)*coincidence_period + 1
D_phase = z_phase + 1

# A two-unit clock of period P:
# x'=[x+1-P*s]+, s'=[x+1-P*s-(P-2)]+.
# On its invariant cycle, s is a unit pulse at x=P-1.
periods = [coincidence_period, z_period, z_period]
phases = [E_phase, z_phase, D_phase]
TW = np.zeros((6,6), dtype=np.float64)
tb = np.zeros(6, dtype=np.float64)
th = np.zeros(6, dtype=np.float64)
for i, (P, phase) in enumerate(zip(periods, phases)):
    k = 2*i
    TW[k:k+2, k:k+2] = [[1, -P], [1, -P]]
    tb[k:k+2] = [1, 3-P]
    th[k] = P-1-phase
    assert 0 <= th[k] <= P-2

TV = np.zeros((4,6), dtype=np.float64)
TV[3,1] = 3
TV[2,3] = 4
TV[1,5] = 2
tc = sc.copy()
np.savez("/work/answer.npz", W=TW, b=tb, V=TV, c=tc, h0=th)

# Predetermined diagnostic inputs: vary only the initial event count.
# These are chosen starting states, not states obtained by rolling out a network.
source_inputs = np.repeat(sh[None,:], count_modulus, axis=0)
target_inputs = np.zeros_like(source_inputs)
for m in range(count_modulus):
    source_inputs[m,0] = m/4
    target_inputs[m,:6] = th
    target_inputs[m,2] += m*coincidence_period
    target_inputs[m,4] += m*coincidence_period
np.save("/work/source_inputs.npy", source_inputs)
np.save("/work/target_inputs.npy", target_inputs)

print("Clock periods:", periods)
print("Pulse phase residues:", phases)
print("Target W:\n", TW)
print("Target b:", tb)
print("Target V:\n", TV)
print("Target c:", tc)
print("Target h0:", th)
