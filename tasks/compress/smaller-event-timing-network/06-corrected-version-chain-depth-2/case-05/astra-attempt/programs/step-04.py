# WHY: Verify the normalized weight identities, then synthesize four exact
# two-unit clocks and prepare independently chosen counter-initialization tests.
# This code does not evaluate any recurrent transition or network output.
import numpy as np
from sympy.ntheory.modular import crt
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
A, sb, SV, sc, sh0 = [np.asarray(W[k]) for k in ("W", "b", "V", "c", "h0")]

# Backward dependency analysis using weights only.
active = set(map(int, np.flatnonzero(np.any(SV != 0, axis=0))))
while True:
    expanded = active | {
        int(j) for i in active for j in np.flatnonzero(A[i])
    }
    if expanded == active:
        break
    active = expanded

# Normalized coordinates:
# x9,p9,x11,p11,delayed_p11,event,z6,q6,z36,q36,delayed_q36.
idx = np.array([6,4,8,14,7,9,18,13,1,17,5])
scale = np.array([1/4,1/2,1/32,1/2,32,1,2,1/8,2,32,4],
                 dtype=np.float64)
assert active == set(map(int, idx))
N = scale[:,None] * A[np.ix_(idx,idx)] / scale[None,:]
nb = scale * sb[idx]
nh0 = scale * sh0[idx]

E = np.zeros((11,11), dtype=np.float64)
eb = np.zeros(11, dtype=np.float64)
E[0,[0,1]], eb[0] = [1,-9], 1
E[1,[0,1]], eb[1] = [1,-9], -6
E[2,[2,3]], eb[2] = [1,-11], 1
E[3,[2,3]], eb[3] = [1,-11], -8
E[4,[2,3]] = [-1,11]
E[5,[1,4]], eb[5] = [1,1], -1
E[6,[5,6,7]] = [1,1,-6]
E[7,[5,6,7]], eb[7] = [1,1,-6], -5
E[8,[7,8,9]] = [1,1,-6]
E[9,[7,8,9]], eb[9] = [1,1,-6], -5
E[10,9] = 1
assert np.array_equal(N, E)
assert np.array_equal(nb, eb)
assert np.array_equal(nh0, [4,0,6,0,0,0,2,0,0,0,0])
EV = np.zeros((4,11), dtype=np.float64)
EV[0,10], EV[1,5], EV[2,7], EV[3,9] = 4,2,1,4
assert np.array_equal(SV[:,idx] / scale[None,:], EV)

# Clock algebra: for period P, the invariant integer cycle is
# p=0, 0<=x<=P-2, or (x,p)=(P-1,1).
# x'=relu(x-P*p+1), p'=relu(x-P*p+3-P).
# Compose the coincidence congruences, including both explicit delays.
P9, P11 = int(-N[0,1]), int(-N[2,3])
r9 = P9 - 1 - int(nh0[0])
r11 = P11 - 1 - int(nh0[2])
base_phase, base_period = map(int, crt([P9,P11], [r9+1,r11+2]))
M1, M2 = int(-N[6,7]), int(-N[8,9])
periods = np.array([base_period*M1*M2, base_period,
                    base_period*M1, base_period*M1*M2], dtype=np.int64)

def synthesis_initial_state(a, b):
    # Static phase composition for separated pulses and counter seeds a,b.
    phase6 = base_phase + (M1-1-a)*base_period + 1
    phase36 = phase6 + (M2-1-b)*(base_period*M1) + 1
    phases = np.array([phase36+1, base_phase, phase6, phase36],
                      dtype=np.int64)
    assert np.all((phases > 0) & (phases < periods))
    result = np.zeros(8, dtype=np.float64)
    result[::2] = periods - 1 - phases
    return result

TW = np.zeros((8,8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4,8), dtype=np.float64)
for j, P in enumerate(periods):
    k = 2*j
    TW[k:k+2,k] = 1
    TW[k:k+2,k+1] = -int(P)
    Tb[k:k+2] = [1,3-int(P)]
    TV[j,k+1] = [4,2,1,4][j]
Th0 = synthesis_initial_state(int(nh0[6]), int(nh0[8]))
np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=sc.copy().astype(np.float64), h0=Th0)

# These are chosen initial states, not computed future hidden states.
cases = [(2,0),(2,5),(5,5),(0,5),(1,5),(3,5),(4,5)]
source_inputs, target_inputs = [], []
for a,b in cases:
    s = sh0.copy()
    s[18], s[1] = a/2, b/2
    t = np.zeros(19, dtype=np.float64)
    t[:8] = synthesis_initial_state(a,b)
    source_inputs.append(s)
    target_inputs.append(t)
np.save("/work/source_inputs.npy", np.array(source_inputs))
np.save("/work/target_inputs.npy", np.array(target_inputs))
print("Active source units:", sorted(active))
print("Normalized weight identities: exact")
print("Target periods:", periods)
print("Target h0:", Th0)
print("Prepared test counter seeds:", cases)
print("Saved /work/answer.npz")
