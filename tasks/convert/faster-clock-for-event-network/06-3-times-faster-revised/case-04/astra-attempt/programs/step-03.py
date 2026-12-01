# WHY: Construct clocks using algebraic period/phase transformations of the weights,
# not network execution or fitting to observed behavior.
import numpy as np
import json
from sympy.ntheory.modular import crt

S = W
PB, PC, PD = (int(-S["W"][i,i]) for i in (2,3,19))
NB, NF = (int(-S["W"][i,i]) for i in (15,4))
phaseB = PB - 1 - int(S["h0"][9] / S["b"][9])
phaseC = PC - 1 - int(S["h0"][16] / S["b"][16])
phaseD = PD - 1 - int(S["h0"][7] / S["b"][7])

def conjunction(periods, phases):
    a, m = crt(periods, phases)
    return int(m), int(a)

# h13 is the delayed conjunction of the B and D clock pulses.
Pe, ae = conjunction([PB, PD], [phaseB, phaseD])
ae = (ae + 1) % Pe

# h6,h15 count h13 events, with normalized initial counter 1.
initialE = int(S["h0"][6] / 2)
PE = NB * Pe
aE = (ae + 1 + (NB - 1 - initialE) * Pe) % PE

# h12 is the C pulse delayed once. h18 and h5 are conjunctions.
PF_input, aF_input = conjunction([PC, PE], [(phaseC + 1) % PC, aE])
aF_input = (aF_input + 1) % PF_input
P5, a5 = conjunction([PC, PE], [phaseC, aE])
a5 = (a5 + 1) % P5

# h17,h4 count h18 events, also with normalized initial counter 1.
initialF = int(S["h0"][17] / (1/8))
PF = NF * PF_input
aF = (aF_input + 1 + (NF - 1 - initialF) * PF_input) % PF

periods = [PF, Pe, PF_input, P5]
phases = [aF, ae, aF_input, a5]
amplitudes = [2, 1, 3, 1]
rate = int(S["rate"][0])
target_phases = [(a * pow(rate, -1, p)) % p
                 for p, a in zip(periods, phases)]

A = np.zeros((8, 8), dtype=np.float64)
b = np.zeros(8, dtype=np.float64)
V = np.zeros((4, 8), dtype=np.float64)
h0 = np.zeros(8, dtype=np.float64)
for j, (p, a, amp) in enumerate(zip(periods, target_phases, amplitudes)):
    x, q = 2*j, 2*j+1
    A[x, x], A[x, q] = 1, -p
    A[q, x], A[q, q] = 1, -p
    b[x], b[q] = 1, -(p-3)
    h0[x] = (p-1-a) % p
    h0[q] = float(a == 0)
    V[j, q] = amp
c = np.array(S["c"], dtype=np.float64, copy=True)
np.savez("/work/answer.npz", W=A, b=b, V=V, c=c, h0=h0)

np.save("/work/source_start.npy", np.array(S["h0"], copy=True)[None, :])
target_input = np.zeros((1,20), dtype=np.float64)
target_input[0,:8] = h0
np.save("/work/target_start.npy", target_input)

design = dict(source_periods=periods, source_phases=phases,
              target_phases=target_phases, amplitudes=amplitudes)
with open("/work/design.json", "w") as f:
    json.dump(design, f)
print(design)
print("W:", A)
print("b:", b)
print("h0:", h0)
print("V:", V)
print("c:", c)
