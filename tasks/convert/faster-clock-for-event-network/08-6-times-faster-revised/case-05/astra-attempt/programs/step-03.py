# WHY: Positively rescale the source equations, derive event congruences from
# their clock/counter structure, and write an analytic eight-unit replacement.
# This does not evaluate either network.
import numpy as np
import json, math
from sympy.ntheory.modular import crt

src = W
scale = np.array([4, 1/16, 1, 8, 2, 1/8, 32, 2, 1/32,
                  1/8, 1/2, 8, 8, 2, 1, 32, 2], dtype=np.float64)
A = src["W"] * scale[None, :] / scale[:, None]
beta = src["b"] / scale
R = src["V"] * scale[None, :]
initial = src["h0"] / scale
assert np.all(A == np.rint(A))
assert np.all(beta == np.rint(beta))
assert np.all(initial == np.rint(initial))

names = ["reset_A", "unused_AND", "count_E", "reset_B", "clock_C",
         "pulse_B", "count_D", "out0_gate", "pulse_C", "clock_B",
         "clock_A", "unused_reset_C", "pulse_D", "pulse_E",
         "unused_gate", "pulse_A", "pulse_AB"]
for i in range(17):
    terms = [(names[j], int(A[i,j])) for j in np.flatnonzero(A[i])]
    print(names[i], "incoming =", terms, "bias =", int(beta[i]),
          "initial =", int(initial[i]))
print("Normalized readout:\n", R)

# Generic base-clock mechanism:
# x' = [x - P*z + 1]+, z' = [x - P*z + 3-P]+.
# On its integer cycle, z marks phase P-1; reset marks the following phase.
pA, pB, pC = (int(-A[i,j]) for i,j in [(10,15),(9,5),(4,8)])
reset_A = (-int(initial[10])) % pA
reset_B = (-int(initial[9])) % pB
phase_C = (pC - 1 - int(initial[4])) % pC

coincidence, period_AB = map(int, crt([pA,pB], [reset_A,reset_B]))
phase_AB = (coincidence + 1) % period_AB  # AND gate delay

# Driven-counter mechanism:
# x' = [x - M*z + e]+, z' = [x - M*z + e - (M-1)]+.
# With isolated binary events, it emits once per M input events, delayed one step.
mod_D = int(-A[6,12])
mod_E = int(-A[2,13])
period_D = mod_D * period_AB
phase_D = phase_AB + (mod_D - int(initial[6]) - 1)*period_AB + 1
period_E = mod_E * period_D
phase_E = phase_D + (mod_E - int(initial[2]) - 1)*period_D + 1

coincidence_0, period_0 = map(int, crt([pC,period_D], [phase_C,phase_D]))
phase_0 = (coincidence_0 + 1) % period_0

periods = [period_0, period_D, period_AB, period_E]
phases = [phase_0, phase_D, phase_AB, phase_E]
amplitudes = [R[0,7], R[1,12], R[2,16], R[3,13]]
rate = int(src["rate"][0])

# Solve rate*t = phase (mod period) for each output event stream.
target_periods, target_phases = [], []
for p, a in zip(periods, phases):
    d = math.gcd(p, rate)
    assert a % d == 0
    q = p // d
    f = ((a // d) * pow(rate // d, -1, q)) % q
    target_periods.append(q)
    target_phases.append(f)

TW = np.zeros((8,8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4,8), dtype=np.float64)
Th0 = np.zeros(8, dtype=np.float64)
for j, (p,a,amp) in enumerate(zip(target_periods,target_phases,amplitudes)):
    x,z = 2*j,2*j+1
    TW[x,x] = TW[z,x] = 1
    TW[x,z] = TW[z,z] = -p
    Tb[x], Tb[z] = 1, 3-p
    Th0[x] = (p-1-a) % p
    Th0[z] = int(a == 0)
    TV[j,z] = amp

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=src["c"].copy(), h0=Th0)
np.save("/work/source_input.npy", src["h0"][None,:])
candidate_input = np.zeros((1,17), dtype=np.float64)
candidate_input[0,:8] = Th0
np.save("/work/candidate_input.npy", candidate_input)

design = dict(source_periods=periods, source_phases=phases,
              target_periods=target_periods, target_phases=target_phases,
              amplitudes=list(map(float,amplitudes)), rate=rate)
with open("/work/design.json","w") as f:
    json.dump(design,f,indent=2)
print("Derived timing parameters:", design)
print("Target h0:", Th0)
