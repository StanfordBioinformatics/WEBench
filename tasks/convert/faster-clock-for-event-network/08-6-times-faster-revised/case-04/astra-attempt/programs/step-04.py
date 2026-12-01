# WHY: Normalize coefficients, derive event congruences algebraically, and synthesize
# three exact integer pulse clocks. No network trajectory is evaluated.
import numpy as np
import math, json
from sympy.ntheory.modular import crt

src = np.load("/work/source_parameters.npz")
scale = np.array([
    32, 2, 2, 4, 1/16, 1/16, 32, 1/16, 8, 1/4,
    4, 2, 1/2, 1/2, 4, 1/4, 1/32, 4, 1/8, 16
], dtype=np.float64)
A = src["W"] * scale[None, :] / scale[:, None]
d = src["b"] / scale
initial_parameters = src["h0"] / scale
R = src["V"] * scale[None, :]

# Verify every normalized row against the stated mechanism.
rows = [
    ({0:1,5:-7},1), ({7:-1,14:10},0),
    ({2:-10,3:1},-7), ({2:-10,3:1},1),
    ({2:1,11:1},-1), ({0:1,5:-7},-4),
    ({2:10,3:-1},0), ({7:1,14:-10},1),
    ({8:-5,10:1,11:1},-4), ({8:1,9:-5,17:1},-4),
    ({8:-5,10:1,11:1},0), ({6:1,15:1},-1),
    ({5:1,9:1},-1), ({13:1,15:-11},1),
    ({7:1,14:-10},-7), ({13:1,15:-11},-8),
    ({12:1,18:1},-1), ({8:1,9:-5,17:1},0),
    ({0:-1,5:7},0), ({13:-1,15:11},0)
]
for i, (terms, bias) in enumerate(rows):
    expected = np.zeros(20)
    for j, value in terms.items():
        expected[j] = value
    assert np.array_equal(A[i], expected)
    assert d[i] == bias

def intersect(a, T, b, U):
    phase, period = crt([T, U], [a, b])
    return int(period), int(phase)

# The canonical clock has q=(time+initial_phase) mod P,
# and its pulse is the indicator q=P-1. Reset detectors delay it by one.
PA, PB, PD = 7, 10, 11
aA = (PA - 1 - int(initial_parameters[0])) % PA
a_reset_B = (PB - int(initial_parameters[3])) % PB
aD = (PD - 1 - int(initial_parameters[13])) % PD
Te, ae_inputs = intersect(a_reset_B, PB, aD, PD)
ae = (ae_inputs + 1) % Te

# Event counter: q'=relu(q+e-M*p), p'=relu(q+e-M*p-(M-1)).
M, N = 5, 5
TE = M * Te
aE = ae + (M - 1 - int(initial_parameters[10])) * Te + 1
TF = N * TE
aF = aE + (N - 1 - int(initial_parameters[17])) * TE + 1

# The final conjunction uses pA and pF, with two steps of delay.
T0, a0_inputs = intersect(aA, PA, aF, TF)
a0 = (a0_inputs + 2) % T0
source_schedules = [(T0,a0), (TE,aE), (Te,ae), (TF,aF)]

rate = int(src["rate"][0])
def decimate(T, a):
    g = math.gcd(T, rate)
    if a % g:
        return None
    period = T // g
    phase = ((a // g) * pow(rate // g, -1, period)) % period
    return period, phase

target_schedules = [decimate(T,a) for T,a in source_schedules]
print("Source symbolic schedules:", source_schedules)
print("Target symbolic schedules:", target_schedules)

out_units = [16, 8, 11, 9]
amplitudes = [float(R[j,i]) for j,i in enumerate(out_units)]
tw = np.zeros((6,6), dtype=np.float64)
tb = np.zeros(6, dtype=np.float64)
tv = np.zeros((4,6), dtype=np.float64)
th = np.zeros(6, dtype=np.float64)

pair = 0
for j, schedule in enumerate(target_schedules):
    if schedule is None:
        continue
    P, phase = schedule
    assert P >= 3
    q, p = 2*pair, 2*pair+1
    tw[q,q] = tw[p,q] = 1
    tw[q,p] = tw[p,p] = -P
    tb[q], tb[p] = 1, 3-P
    th[q] = (P-1-phase) % P
    th[p] = int(phase == 0)
    tv[j,p] = amplitudes[j]
    pair += 1
assert pair == 3
np.savez("/work/answer.npz", W=tw, b=tb, V=tv,
         c=src["c"].astype(np.float64), h0=th)

np.save("/work/source_start.npy", src["h0"][None,:])
padded = np.zeros((1,20), dtype=np.float64)
padded[0,:6] = th
np.save("/work/target_start.npy", padded)
with open("/work/design.json", "w") as f:
    json.dump({"source_schedules": source_schedules,
               "target_schedules": target_schedules,
               "amplitudes": amplitudes}, f)
print("W:\n", tw)
print("b:", tb)
print("V:\n", tv)
print("c:", src["c"])
print("h0:", th)
