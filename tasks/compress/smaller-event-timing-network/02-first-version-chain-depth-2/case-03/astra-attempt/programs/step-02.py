# WHY: Verify a symbolic, weight-only reduction and construct four modular clocks.
# No recurrence is evaluated; test states are chosen inputs, not rolled-out states.
import numpy as np
from pathlib import Path

src = {k: np.array(v, copy=True) for k, v in W.items()}
np.savez("/work/source_weights.npz", **src)

names = ["a","A","u","b","B","d","D","v","f","n","e","g","k","q"]
idx = np.array([0,10,7,1,16,18,2,9,15,17,13,6,5,12])
scale = np.array([1/8,4,4,1,1/8,32,1,1/32,32,1/2,1/4,16,1/4,1/16])
pos = {name:i for i,name in enumerate(names)}
M = scale[:,None] * src["W"][np.ix_(idx,idx)] / scale[None,:]
bb = scale * src["b"][idx]
O = src["V"][:,idx] / scale[None,:]
expected = np.zeros_like(M)
expected_b = np.zeros_like(bb)
equations = {
    "a": ({"a":1,"A":-9},1),
    "A": ({"a":1,"A":-9},-6),
    "u": ({"a":-1,"A":9},0),
    "b": ({"b":1,"B":-10},1),
    "B": ({"b":1,"B":-10},-7),
    "d": ({"d":1,"D":-11},1),
    "D": ({"d":1,"D":-11},-8),
    "v": ({"d":-1,"D":11},0),
    "f": ({"v":1,"B":1},-1),
    "n": ({"n":1,"f":1,"e":-8},0),
    "e": ({"n":1,"f":1,"e":-8},-7),
    "g": ({"u":1,"e":1},-1),
    "k": ({"k":1,"g":1,"q":-8},0),
    "q": ({"k":1,"g":1,"q":-8},-7),
}
for name,(terms,bias) in equations.items():
    i = pos[name]
    for other,value in terms.items():
        expected[i,pos[other]] = value
    expected_b[i] = bias
assert np.array_equal(M,expected)
assert np.array_equal(bb,expected_b)
unused = np.array(sorted(set(range(19))-set(idx)))
assert not np.any(src["W"][np.ix_(idx,unused)])
assert not np.any(src["V"][:,unused])
expected_O = np.zeros((4,14))
for j,name,value in [(0,"f",3),(1,"g",4),(2,"e",4),(3,"q",3)]:
    expected_O[j,pos[name]] = value
assert np.array_equal(O,expected_O)

def crt_pair(r1,m1,r2,m2):
    return int(r1 + m1 * (((r2-r1)*pow(m1,-1,m2)) % m2))

def phase_coordinates(h):
    # Static coordinate transformation of a supplied starting-state tensor.
    z = scale*h[idx]
    assert np.all(z == np.floor(z))
    a, A, u, b, B, d, D, v, f, n, e, g, k, q = map(int,z)
    P = crt_pair((b+9)%10,10,(d+9)%11,11)
    Q = 110*n + P - 1
    R = crt_pair((Q-1)%880,880,(a+7)%9,9)
    S = 7920*k + R - 1
    phases = np.array([P,Q,R,S], dtype=np.float64)
    events = np.array([f,e,g,q], dtype=np.float64)
    periods = np.array([110,880,7920,63360])
    assert np.all((phases >= 0) & (phases < periods))
    assert np.array_equal(events, (phases == periods-1).astype(float))
    result = np.empty(8,dtype=np.float64)
    result[0::2] = phases
    result[1::2] = events
    return result

periods = [110,880,7920,63360]
target_W = np.zeros((8,8),dtype=np.float64)
target_b = np.zeros(8,dtype=np.float64)
for r,L in enumerate(periods):
    i = 2*r
    target_W[i:i+2,i] = 1
    target_W[i:i+2,i+1] = -L
    target_b[i:i+2] = [1,3-L]
target_V = np.zeros((4,8),dtype=np.float64)
target_V[0,1] = 3
target_V[1,5] = 4
target_V[2,3] = 4
target_V[3,7] = 3
target_h0 = phase_coordinates(src["h0"])
np.savez("/work/answer.npz", W=target_W, b=target_b,
         V=target_V, c=src["c"], h0=target_h0)

# A predeclared test suite: the supplied initial state, plus seven chosen
# invariant-domain states with counters near their thresholds.
source_inputs = [src["h0"].copy()]
for a in range(1,8):
    h = src["h0"].copy()
    h[0] = 8*a
    h[17] = 2*7
    h[5] = 4*7
    source_inputs.append(h)
source_inputs = np.array(source_inputs)
target_inputs = np.zeros((len(source_inputs),19),dtype=np.float64)
for i,h in enumerate(source_inputs):
    target_inputs[i,:8] = phase_coordinates(h)
np.save("/work/source_inputs.npy", source_inputs)
np.save("/work/target_inputs.npy", target_inputs)

proof = r"""
All identities are symbolic over integer invariant sets, not trajectory evaluations.
Normalized source coordinates:
(a,A,u,b,B,d,D,v,f,n,e,g,k,q)
= (h0/8,4h10,4h7,h1,h16/8,32h18,h2,h9/32,32h15,
   h17/2,h13/4,16h6,h5/4,h12/16).

Primitive invariant:
a in [0,8], A=[a=8], u=[a=0];
b in [0,9], B=[b=9];
d in [0,10], D=[d=10].
Their phases advance by one modulo 9,10,11.
The coincidence relation is f=[b=0 and d=1].

Define P by P=b+9 mod 10 and P=d+9 mod 11, 0<=P<110.
Then f=[P=109], and P advances by one modulo 110.

Define Q=110*n+P-1, require 0<=Q<880 and e=[Q=879].
This enforces n=8 only when P=0 and excludes n=P=0.
The source equations imply n'=n+f-8e >=0.
Thus Q'=110*n'+P'-1=Q+1-880e.
The source e' equation equals [Q'=879] on this invariant set.

The second coincidence relation is g=[a=1 and Q=0].
Define R by R=a+7 mod 9 and R=Q-1 mod 880, 0<=R<7920.
Then g=[R=7919], and R advances by one modulo 7920.

Define S=7920*k+R-1, require 0<=S<63360 and q=[S=63359].
As above, k'=k+g-8q >=0 and S'=S+1-63360q,
with the source q' equation equal to [S'=63359].

A period L clock has phase p in [0,L-1] and z=[p=L-1].
Its two ReLU rows are p'=relu(p-L*z+1),
z'=relu(p-L*z+3-L).
The invariant is preserved and the phase advances modulo L.

Readout is (3f-3,4g+2,4e-2,3q+1).
The supplied h0 satisfies all primitive, coincidence and counter invariants.
All retained and constructed arithmetic is integral after dyadic rescaling,
with values far below 2**53.
"""
Path("/work/design.txt").write_text(proof)
print("Verified normalized weight equations and removal of five unused units.")
print("Periods:", periods)
print("Target h0:", target_h0)
print("Target b:", target_b)
print("Prepared input pairs:", len(source_inputs))
print("Files: answer.npz, design.txt, source_inputs.npy, target_inputs.npy")
