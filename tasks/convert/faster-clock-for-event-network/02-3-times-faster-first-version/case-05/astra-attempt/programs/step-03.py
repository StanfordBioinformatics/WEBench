# WHY: Construct the target by invariant/CRT analysis of the weight-defined
# clocks and counters. This does not execute a network or fit behavioral data.
import numpy as np
import json
from math import gcd, lcm
from sympy.ntheory.modular import crt

S = W
A, b, V, c, h = (S[k] for k in ("W", "b", "V", "c", "h0"))
r = int(S["rate"][0])

# Weight-derived normalizations:
# a=h[0]/8, pa=h[7]/4: modulus 8
# d=h[8]*2, pd=h[13]*16: modulus 11
# e=h[16]/8, pe=h[19]/2: modulus 13
# Each has x'=relu(x-L*p+1), p'=relu(x-L*p+3-L).
# On its invariant integer cycle p=1 precisely at x=L-1.
LA, LC, LD = 8, 11, 13
a0, d0, e0 = int(h[0]/8), int(h[8]*2), int(h[16]/8)
assert (a0, d0, e0) == (2, 3, 6)
assert h[7] == h[13] == h[19] == 0

# h[3] is the modulus-8 wrap pulse.
# 4*h[17] is the modulus-13 wrap pulse.
# h[10]/32 is the AND of the modulus-11 terminal pulse and
# the modulus-13 wrap pulse, delayed by one step.
wrapA = (-a0) % LA
terminalC = (LC - 1 - d0) % LC
wrapD = (-e0) % LD
PE = lcm(LC, LD)
phaseE = (int(crt([LC, LD], [terminalC, wrapD])[0]) + 1) % PE

# z=32*h[9], g=h[11]/32:
# z'=relu(z+E-7*g), g'=relu(z+E-7*g-6).
# Isolated E pulses advance this seven-event counter.
z0 = int(32*h[9])
countG = 7
PG = countG * PE
phaseG = phaseE + (countG-z0-1)*PE + 1

# F=h[12]=AND(h[3], g), delayed by one step.
PF = lcm(LA, PG)
phaseF = (int(crt([LA, PG], [wrapA, phaseG])[0]) + 1) % PF
phaseDelayedF = (phaseF + 1) % PF

# u=h[5]/32, p=h[18]/8:
# u'=relu(u+F-6*p), p'=relu(u+F-6*p-5).
# Thus y[0]=-1+5*p; p marks every sixth F, delayed one step.
u0 = int(h[5]/32)
countP = 6
PP = countP * PF
phaseP = phaseF + (countP-u0-1)*PF + 1
assert h[2] == h[3] == h[10] == h[11] == h[12] == h[17] == h[18] == 0
assert phaseP % gcd(PP, r) != 0  # No p pulse survives subsampling.

# Remaining outputs are y[1]=1+F_delayed, y[2]=1+E, y[3]=2+3*F.
specs = [
    ("E", PE, phaseE, 2, 1.0),
    ("F", PF, phaseF, 3, 3.0),
    ("delayed_F", PF, phaseDelayedF, 1, 1.0),
]
TW = np.zeros((6, 6), dtype=np.float64)
Tb = np.zeros(6, dtype=np.float64)
TV = np.zeros((4, 6), dtype=np.float64)
Tc = np.array([-1., 1., 1., 2.], dtype=np.float64)
Th = np.zeros(6, dtype=np.float64)
metadata = {"source_events": {
    "E": [PE, phaseE], "G": [PG, phaseG],
    "F": [PF, phaseF], "delayed_F": [PF, phaseDelayedF],
    "P": [PP, phaseP]}, "target_clocks": []}

for k, (name, period, phase, out, gain) in enumerate(specs):
    assert gcd(r, period) == 1
    target_phase = (phase * pow(r, -1, period)) % period
    x, p = 2*k, 2*k+1
    TW[x, x] = TW[p, x] = 1.
    TW[x, p] = TW[p, p] = -float(period)
    Tb[x], Tb[p] = 1., float(3-period)
    Th[x] = float((period-1-target_phase) % period)
    Th[p] = float(target_phase == 0)
    TV[out, p] = gain
    metadata["target_clocks"].append({
        "name": name, "period": period, "phase": target_phase})

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV, c=Tc, h0=Th)
np.save("/work/source_inputs.npy", np.array([h], dtype=np.float64))
target_input = np.zeros((1, 20), dtype=np.float64)
target_input[0, :6] = Th
np.save("/work/target_inputs.npy", target_input)
with open("/work/design.json", "w") as f:
    json.dump(metadata, f, indent=2)
print(json.dumps(metadata, indent=2))
print("Target initial state:", Th)
print("W:\n", TW, "\nb:", Tb, "\nV:\n", TV, "\nc:", Tc)
