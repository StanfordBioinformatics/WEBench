# WHY: Derive re-clocked event parameters algebraically and write three exact integer pulse clocks.
import json
import math
import numpy as np
from sympy.ntheory.modular import crt

# Parameters read from the normalized counter equations.
Pa, Pb, Pc, Pd = 8, 7, 13, 13
a0, b0, c0, d0 = 3, 2, 4, 5
Mu, u0, Mv, v0 = 8, 2, 5, 3
rate = int(W["rate"][0])

# Intersection of zero-clock congruences, followed by the coincidence gate.
zero_phase, Pe = map(int, crt([Pa, Pb], [-a0, -b0]))
phi_e = zero_phase + 1

# For threshold M and initial count q, overflow follows the (M-q)-th input event.
Pu = Mu * Pe
phi_u = phi_e + 1 + (Mu-u0-1)*Pe
phi_g = phi_u + 1
Pv = Mv * Pu
phi_v = phi_g + 1 + (Mv-v0-1)*Pu

def coincidence_with_clock(clock_period, clock_phase):
    k = ((clock_phase-phi_v) * pow(Pv, -1, clock_period)) % clock_period
    return Pv*clock_period, phi_v + k*Pv + 1

# C's zero flag and D's terminal flag, each gated with pv and delayed one step.
P_gate_c, phi_gate_c = coincidence_with_clock(Pc, (-c0) % Pc)
P_gate_d, phi_gate_d = coincidence_with_clock(Pd, (Pd-1-d0) % Pd)

def reclock(period, phase):
    g = math.gcd(period, rate)
    if phase % g:
        return None
    new_period = period // g
    new_phase = (phase//g * pow(rate//g, -1, new_period)) % new_period
    return new_period, new_phase

target_events = [reclock(Pe, phi_e),
                 reclock(P_gate_d, phi_gate_d),
                 reclock(P_gate_c, phi_gate_c)]
assert reclock(Pv, phi_v) is None

A = np.zeros((6,6), dtype=np.float64)
bias = np.zeros(6, dtype=np.float64)
readout = np.zeros((4,6), dtype=np.float64)
offset = np.array([0,0,-2,0], dtype=np.float64)
initial = np.zeros(6, dtype=np.float64)

# Invariant: x cycles through 0,...,L-1; p = max(x-(L-2),0).
# Thus p is a unit impulse of period L, with the specified initial phase.
for j, ((L, phase), amplitude) in enumerate(zip(target_events, [4,5,1])):
    assert 1 <= phase < L
    x, p = 2*j, 2*j+1
    A[x,x] = A[p,x] = 1
    A[x,p] = A[p,p] = -L
    bias[x] = 1
    bias[p] = 3-L
    initial[x] = L-1-phase
    readout[j,p] = amplitude

np.savez("/work/answer.npz", W=A, b=bias, V=readout, c=offset, h0=initial)
padded = np.zeros((1,21), dtype=np.float64)
padded[0,:6] = initial
np.save("/work/target_input.npy", padded)
derivation = {
    "source_event_period_phase": {
        "e": [Pe, phi_e], "pu": [Pu, phi_u], "pv": [Pv, phi_v],
        "gate_d": [P_gate_d, phi_gate_d], "gate_c": [P_gate_c, phi_gate_c]},
    "target_period_phase": target_events
}
with open("/work/event_derivation.json", "w") as f:
    json.dump(derivation, f, indent=2)
print(json.dumps(derivation, indent=2))
print("W:\n", A, "\nb:", bias, "\nV:\n", readout,
      "\nc:", offset, "\nh0:", initial)
