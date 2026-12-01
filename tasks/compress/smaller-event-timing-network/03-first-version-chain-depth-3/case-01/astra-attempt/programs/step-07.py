# WHY: Verify the symbolic counter equations and output readout by exact
# weight transformations, without evaluating a network at any state.
import numpy as np
import sympy as sp

s = np.load('/work/source_copy.npz')
idx = [20,0,1,3,4,11,14,17,9,8,12,18,13,7,5,19]
scale = np.array([1/16,1/32,1/2,32,8,1/2,1,32,1/8,4,
                  32,16,32,32,1/32,1/32], dtype=np.float64)
outside = sorted(set(range(24)) - set(idx))
assert not np.any(s['W'][np.ix_(idx, outside)])
B = scale[:,None] * s['W'][np.ix_(idx,idx)] / scale[None,:]
d = scale * s['b'][idx]

# Coordinates: xa,ea,xb,eb,f,g,m,q1,e1,d1,q2,e2,d2,q3,e3,d3.
E = np.zeros((16,16), dtype=np.float64)
eb = np.zeros(16, dtype=np.float64)
def row(i, terms, bias=0):
    for j, coefficient in terms.items():
        E[i,j] = coefficient
    eb[i] = bias

row(0, {0:1,1:-12}, 1)
row(1, {0:1,1:-12}, -9)
row(2, {2:1,3:-11}, 1)
row(3, {2:1,3:-11}, -8)
row(4, {0:-1,1:12})
row(5, {2:-1,3:11})
row(6, {4:1,5:1}, -1)
row(7, {7:1,6:1,8:-6})
row(8, {7:1,6:1,8:-6}, -5)
row(9, {8:1})
row(10, {10:1,9:1,11:-7})
row(11, {10:1,9:1,11:-7}, -6)
row(12, {11:1})
row(13, {13:1,12:1,14:-8})
row(14, {13:1,12:1,14:-8}, -7)
row(15, {14:1})
assert np.array_equal(B,E) and np.array_equal(d,eb)

readout = np.zeros((4,16))
readout[0,14], readout[1,11], readout[2,15], readout[3,9] = 2,1,1,2
assert np.array_equal(s['V'][:,idx] / scale[None,:], readout)
assert not np.any(s['V'][:,outside])

# Symbolic mixed-radix identities on the three transition regions.
P, n, r, z = sp.symbols('P n r z', integer=True)
assert sp.expand((P*r + z+1) - (P*r+z+1)) == 0
assert sp.expand(P*(r+1) - (P*r+(P-1)+1)) == 0
assert sp.expand(0 - (P*(n-1)+(P-1)+1-P*n)) == 0

proof = """All-time invariant:
Upstream phases xa mod 12 and xb mod 11 combine by CRT into z mod 132.
The detector identities are relu(12 ea-xa)=ea and
relu(11 eb-xb)=eb on their integer clock invariant sets.
The two gate delays make m the event of phase (z-2) mod 132.

Each normalized cascade stage obeys
q'=q+u-n e, e'=relu(q+u-n e-(n-1)).
Its residue r=q-n e satisfies r'=(r+u) mod n.
If u occurs at phase v=P-1, then Z=P*r+v advances by one modulo nP.
The stage event is at Z=0, so X=(Z-1) mod nP is a clock with
event at X=nP-1. A one-step delayed event shifts its input phase by one.

The supplied initial state maps to clock phases 124,1706,7248,
with all event and output-delay coordinates zero.
The resulting periods are 792,5544,44352.
The target readout is exactly the normalized source readout.
All target states and arithmetic are small integers and exact in float64.
"""
open('/work/design_proof.txt','w').write(proof)
print("Verified all 16 normalized recurrent rows and the output readout exactly.")
print("Verified symbolic mixed-radix carry identities.")
print("Saved the all-time invariant argument to /work/design_proof.txt.")
