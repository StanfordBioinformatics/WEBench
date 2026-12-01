# WHY: Construct an exact compression from the source's counter mechanism,
# using only weights and initial-state parameters, with no network execution.
import numpy as np
import json
from sympy.ntheory.modular import crt

S = W
A, sb, sh = S["W"], S["b"], S["h0"]

# Normalized source coordinates:
# xA=h14/32, aA=h1/2; xB=h15/16, aB=h11/8.
# xD=h7, aD=2*h8; xE=h10/8, aE=h4.
# Each base clock has x'=relu(x-P*a+1), a'=relu(x-P*a+3-P).
pA, pB = int(-A[1, 1]), int(-A[11, 11])
assert pA == 11 and pB == 9
assert sb[14] / 32 == 1 and sb[15] / 16 == 1
assert sb[1] / 2 == 3-pA and sb[11] / 8 == 3-pB
assert A[1, 14] * 32 / 2 == 1
assert A[14, 1] * 2 / 32 == -pA
assert A[11, 15] * 16 / 8 == 1
assert A[15, 11] * 8 / 16 == -pB

phaseA = pA - 1 - int(sh[14] / 32)
phaseB = pB - 1 - int(sh[15] / 16)
# h3/4 is a one-step delay of aB; h5/8 delays their coincidence once more.
coincidence, periodC = map(int, crt([pA, pB], [phaseA, phaseB + 1]))
phaseC = coincidence + 1

# A divide-by-K counter seeded at x needs K-x input events to fire.
K_D = int(1 - 2*sb[8])
K_E = int(1 - sb[4])
xD0, xE0 = int(sh[7]), int(sh[10] / 8)
assert (K_D, K_E) == (5, 6)
periodD = K_D * periodC
periodE = K_E * periodD

def phases_for_seeds(d, e):
    phaseD = phaseC + 1 + (K_D-d-1)*periodC
    phaseE = phaseD + 1 + (K_E-e-1)*periodD
    return [phaseE+1, phaseC, phaseE, phaseD]

periods = [periodE, periodC, periodE, periodD]
phases = phases_for_seeds(xD0, xE0)
amplitudes = [1, 4, 2, 1]
biases = np.array([-2, 0, -2, 0], dtype=np.float64)

tw = np.zeros((8,8), dtype=np.float64)
tb = np.zeros(8, dtype=np.float64)
tv = np.zeros((4,8), dtype=np.float64)

for j, (p, amp) in enumerate(zip(periods, amplitudes)):
    k = 2*j
    tw[k:k+2, k:k+2] = [[1, -p], [1, -p]]
    tb[k:k+2] = [1, 3-p]
    tv[j, k+1] = amp

def initial_clock_coordinates(ph):
    state = np.zeros(8, dtype=np.float64)
    for j, (p, f) in enumerate(zip(periods, ph)):
        assert 0 < f < p
        state[2*j] = p-1-f
    return state

th = initial_clock_coordinates(phases)
np.savez("/work/answer.npz", W=tw, b=tb, V=tv, c=biases, h0=th)

# Predeclare an additional diagnostic seed, derived by the same formula.
# This advances the two slow counter phases so all outputs can be tested
# within EXECUTE's 1,024-step window; it does not change the submitted h0.
source_inputs = np.repeat(sh[None, :], 2, axis=0)
source_inputs[1, 7] = K_D-1
source_inputs[1, 10] = 8*(K_E-1)
diagnostic_phases = phases_for_seeds(K_D-1, K_E-1)
target_inputs = np.zeros((2,16), dtype=np.float64)
target_inputs[0, :8] = th
target_inputs[1, :8] = initial_clock_coordinates(diagnostic_phases)
np.save("/work/source_inputs.npy", source_inputs)
np.save("/work/target_inputs.npy", target_inputs)

report = dict(periods=periods, phases=phases,
              diagnostic_phases=diagnostic_phases,
              normalized_seeds=[xD0, xE0])
with open("/work/design.json", "w") as f:
    json.dump(report, f, indent=2)
print(report)
print("Target h0:", th)
print("W:\n", tw)
print("b:", tb)
print("V:\n", tv)
print("c:", biases)
