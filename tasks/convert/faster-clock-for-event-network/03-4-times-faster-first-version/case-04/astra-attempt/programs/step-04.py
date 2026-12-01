# WHY: Construct the reclocked network analytically from the modular-clock and event-counter recurrences.
import numpy as np
import json
from math import gcd
from sympy.ntheory.modular import crt

# Source clocks have periods 6, 7, 13 and initial phases 2, 2, 1.
# U is the delayed coincidence of the first clock's reset and the second's carry.
u_phase = int(crt([6, 7], [(-2) % 6, (6-2) % 7])[0]) + 1
u_period = 6 * 7

# Each event counter emits upon reaching 7, then subtracts 7.
# Their supplied initial counts are 3 and 1.
e_period = 7 * u_period
e_phase = u_phase + 1 + (7-3-1) * u_period
d_period = 7 * e_period
d_phase = e_phase + 1 + (7-1-1) * e_period

# Output 1 is D delayed one tick.
# Output 2 is D delayed three ticks, gated by Creset delayed two ticks.
mix_period = d_period * 13
mix_phase = int(crt([d_period, 13],
                    [(d_phase+3) % d_period, ((-1) + 2) % 13])[0])

def reclock_congruence(period, phase, rate=4):
    g = gcd(period, rate)
    if phase % g:
        return None
    p = period // g
    a = (phase // g * pow(rate // g, -1, p)) % p
    return p, a

direct_d = reclock_congruence(d_period, d_phase)
specs = [
    (*reclock_congruence(d_period, d_phase+1), 1, 2.0),
    (*reclock_congruence(mix_period, mix_phase), 2, 4.0),
    (*reclock_congruence(e_period, e_phase), 3, 1.0),
]
assert direct_d is None

M = np.zeros((6,6), dtype=np.float64)
b = np.zeros(6, dtype=np.float64)
V = np.zeros((4,6), dtype=np.float64)
h0 = np.zeros(6, dtype=np.float64)

# Invariant: x is in {0,...,P-1}, q=relu(x-(P-2)).
# The two rows implement x -> x+1 mod P and its endpoint pulse.
for k, (period, phase, output, amplitude) in enumerate(specs):
    x, q = 2*k, 2*k+1
    M[x,x] = M[q,x] = 1
    M[x,q] = M[q,q] = -period
    b[x] = 1
    b[q] = 3-period
    h0[x] = period-1-phase
    h0[q] = 0
    V[output,q] = amplitude

c = np.array(W["c"], dtype=np.float64, copy=True)
np.savez("/work/answer.npz", W=M, b=b, V=V, c=c, h0=h0)
start = np.zeros((1,20), dtype=np.float64)
start[0,:6] = h0
np.save("/work/candidate_start.npy", start)

design = dict(u=[u_period,u_phase], e=[e_period,e_phase],
              d=[d_period,d_phase], mix=[mix_period,mix_phase],
              target_specs=specs)
with open("/work/design.json", "w") as f:
    json.dump(design, f, indent=2)
print(json.dumps(design, indent=2))
print("W:\n", M, "\nb:", b, "\nV:\n", V, "\nc:", c, "\nh0:", h0)
