# WHY: Construct weights from the normalized counter mechanism, using CRT and
# algebraic counter/delay identities. This does not evaluate either network.
import numpy as np
from sympy.ntheory.modular import crt

n = np.load("/work/normalized.npz")
A, bn, hn = n["W"], n["b"], n["h0"]
names = list(n["names"])
ix = {str(name): i for i, name in enumerate(names)}

# The base clocks have period -W[q,p]. Their reset detectors add one delay,
# and the AND adds another, giving the congruence 1-q_initial modulo period.
base_periods = [-int(A[ix[q],ix[p]]) for q,p in [("a","pa"),("bclk","pb")]]
base_phases = [(1-int(hn[ix[q]])) % P
               for q,P in zip(["a","bclk"], base_periods)]
phase, period = map(int, crt(base_periods, base_phases))
event = (period, phase)

def counter_clock(incoming, q, p):
    P, F = incoming
    L = -int(A[ix[q],ix[p]])
    initial_count = int(hn[ix[q]])
    assert 0 <= initial_count < L
    # L-initial_count incoming events are needed; recurrence adds one delay.
    return L*P, F + (L-initial_count-1)*P + 1

def delayed(clock):
    P, F = clock
    return P, F+1

p1 = counter_clock(event, "q1", "p1")
d1 = delayed(p1)
p2 = counter_clock(d1, "q2", "p2")
d2 = delayed(p2)
p3 = counter_clock(d2, "q3", "p3")
d3 = delayed(p3)
p4 = counter_clock(d3, "q4", "p4")

clocks = [event, p2, d1, p4]
amplitudes = [5., 4., 4., 2.]
At = np.zeros((8,8), dtype=np.float64)
bt = np.zeros(8, dtype=np.float64)
Vt = np.zeros((4,8), dtype=np.float64)
ht = np.zeros(8, dtype=np.float64)

for j, ((P,F), amplitude) in enumerate(zip(clocks, amplitudes)):
    assert 0 < F < P  # No exceptional startup pulse is needed.
    q, p = 2*j, 2*j+1
    At[q,q] = At[p,q] = 1.
    At[q,p] = At[p,p] = -P
    bt[q], bt[p] = 1., 3-P
    ht[q] = P-1-F
    Vt[j,p] = amplitude

np.savez("/work/answer.npz", W=At, b=bt, V=Vt,
         c=np.asarray(W["c"], dtype=np.float64).copy(), h0=ht)
padded = np.zeros((1,26), dtype=np.float64)
padded[0,:8] = ht
np.save("/work/target_initial.npy", padded)

print("Derived (period, phase) parameters in output order:", clocks)
print("Target h0:", ht)
print("Target b:", bt)
print("Saved /work/answer.npz")
