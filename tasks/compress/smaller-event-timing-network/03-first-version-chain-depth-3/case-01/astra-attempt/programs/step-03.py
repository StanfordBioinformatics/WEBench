# WHY: Construct the eight-unit network by an analytic clock/phase transformation
# of the source weights and initial state. Also prepare independent EXECUTE tests.
import numpy as np
from sympy.ntheory.modular import crt

src = np.load('/work/source_copy.npz')
A, hs = src['W'], src['h0']
pa, pb = int(-A[0,0]), int(-A[3,3])
n1, n2, n3 = int(-A[9,9]), int(-A[18,18]), int(-A[5,5])
L = pa * pb
periods = [L*n1, L*n1*n2, L*n1*n2*n3]

def transform_initial(s):
    # Algebraic coordinates on the counter invariant set, not a time evolution.
    xa, xb = int(s[20]/16), int(s[1]/2)
    z = int(crt([pa, pb], [xa, xb])[0])
    base_phase = (z - 2) % L
    events = [s[9]/8, 16*s[18], s[5]/32]
    residues = [
        32*s[17] - n1*events[0],
        32*s[12] - n2*events[1],
        32*s[7] - n3*events[2],
    ]
    assert all(r == int(r) for r in residues)
    p1 = (L*int(residues[0]) + base_phase - 1) % periods[0]
    p2 = (periods[0]*int(residues[1]) + (p1-1) % periods[0] - 1) % periods[1]
    p3 = (periods[1]*int(residues[2]) + (p2-1) % periods[1] - 1) % periods[2]
    return np.array([p1, events[0], p2, events[1], p3, events[2],
                     4*s[8], s[19]/32], dtype=np.float64)

T = np.zeros((8,8), dtype=np.float64)
b = np.zeros(8, dtype=np.float64)
for k, p in enumerate(periods):
    x, e = 2*k, 2*k+1
    T[x,x], T[x,e], b[x] = 1, -p, 1
    T[e,x], T[e,e], b[e] = 1, -p, 3-p
T[6,1] = 1
T[7,5] = 1
V = np.zeros((4,8), dtype=np.float64)
V[0,5], V[1,3], V[2,7], V[3,6] = 2, 1, 1, 2
c = src['c'].copy()
h0 = transform_initial(hs)
np.savez('/work/answer.npz', W=T, b=b, V=V, c=c, h0=h0)

# Chosen test inputs change counter residues directly; none is computed by
# evolving a network. Test 0 is the supplied initial state.
counts = [(0,2,1), (5,6,7), (5,6,0), (0,6,7)]
source_inputs, candidate_inputs = [], []
for q1, q2, q3 in counts:
    s = hs.copy()
    s[17], s[12], s[7] = q1/32, q2/32, q3/32
    target = np.zeros(24, dtype=np.float64)
    target[:8] = transform_initial(s)
    source_inputs.append(s)
    candidate_inputs.append(target)
np.save('/work/source_inputs.npy', np.array(source_inputs))
np.save('/work/candidate_inputs.npy', np.array(candidate_inputs))

print("Upstream periods:", pa, pb)
print("Cascade radices:", n1, n2, n3)
print("Target periods:", periods)
print("Target h0:", h0)
print("Target W:\n", T)
print("Target b:", b)
print("Prepared four analytically paired starting states.")
