# WHY: Synthesize weights from clock invariants and modular phase equations,
# without evaluating a network trajectory or fitting behavioral data.
import json
import numpy as np
from sympy.ntheory.modular import solve_congruence

Z = np.load("/work/normalized_weights.npz")
A, initial = Z["A"], Z["h0"]
rate = int(W["rate"][0])
Na, Nb, Nc = int(-A[0,1]), int(-A[2,3]), int(-A[4,5])
divider = int(-A[7,8])

# For a period-N clock, q is in 0..N-1 and p = 1 iff q = N-1:
# q' = relu(q - N*p + 1), p' = relu(q - N*p - (N-3)).
# Event dividers maintain x = d - D*e in 0..D-1.
# Their carry requires an incoming pulse. Consequently v vanishes on
# even source steps because g is supported only on even source steps.

def crt_phase(x, nx, y, ny):
    result = solve_congruence((int(x), int(nx)), (int(y), int(ny)))
    assert result is not None
    return tuple(map(int, result))

coincidence, Ti = crt_phase(Na-1-int(initial[0]), Na,
                           Nb-1-int(initial[2]), Nb)
phi_i = (coincidence + 1) % Ti
Te = Ti * divider
phi_k = (Nc - int(initial[4])) % Nc

def phase_parameters(d0):
    # The divider's initial residue determines its carry phase.
    phi_e = (phi_i + 1 + Ti*(divider-int(d0)-1)) % Te
    joint, Tg = crt_phase(phi_e, Te, phi_k, Nc)
    phi_g = (joint + 1) % Tg
    assert Ti % rate == Tg % rate == 0
    assert phi_i % rate == phi_g % rate == 0
    assert phi_i > 0 and phi_g > 0
    return Ti//rate, Tg//rate, phi_i//rate, phi_g//rate

Ns, Ng, ps, pg = phase_parameters(initial[7])
T_W = np.zeros((6,6), dtype=np.float64)
T_b = np.zeros(6, dtype=np.float64)
for q, p, period in [(0,1,Ns), (2,3,Ng)]:
    T_W[q,q] = T_W[p,q] = 1
    T_W[q,p] = T_W[p,p] = -period
    T_b[q] = 1
    T_b[p] = 3-period
T_W[4,3] = 1  # One target-step delay of g.

T_V = np.zeros((4,6), dtype=np.float64)
T_V[0,4] = Z["V"][0,14]
T_V[2,3] = Z["V"][2,10]
T_V[3,1] = Z["V"][3,6]

def target_initial(d0):
    ns, ng, phase_s, phase_g = phase_parameters(d0)
    assert (ns, ng) == (Ns, Ng)
    state = np.array([ns-1-phase_s, 0, ng-1-phase_g, 0, 0, 0],
                     dtype=np.float64)
    assert 0 <= state[0] < ns-1 and 0 <= state[2] < ng-1
    return state

T_h0 = target_initial(initial[7])
np.savez("/work/answer.npz", W=T_W, b=T_b, V=T_V,
         c=Z["c"].copy(), h0=T_h0)

# Predetermine extra tests by changing only the supplied divider residue.
# These are independently specified starting states, not advanced states.
residues = [int(initial[7]), 5, 7]
source_inputs = np.repeat(W["h0"][None,:], len(residues), axis=0).copy()
target_inputs = np.zeros((len(residues), 18), dtype=np.float64)
for row, d0 in enumerate(residues):
    source_inputs[row,11] = d0 / 4
    target_inputs[row,:6] = target_initial(d0)
np.save("/work/source_inputs.npy", source_inputs)
np.save("/work/target_inputs.npy", target_inputs)
with open("/work/phase_design.json", "w") as f:
    json.dump({"residues": residues,
               "parameters": [phase_parameters(d) for d in residues]}, f)

print("Target periods:", Ns, Ng)
print("W:\n", T_W)
print("b:", T_b)
print("V:\n", T_V)
print("c:", Z["c"])
print("h0:", T_h0)
print("Predetermined test initial states:\n", target_inputs[:,:6])
