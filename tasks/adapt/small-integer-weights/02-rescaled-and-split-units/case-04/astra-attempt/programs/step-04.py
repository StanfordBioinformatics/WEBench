# WHY: Write the algebraically recovered integer network and bound its error using weights only, without evaluating any input.
import numpy as np
from fractions import Fraction as F

S=np.load("/work/source_weights.npz")
R=np.load("/work/collapsed.npz")
P=R["P"]; Q=R["Q"]
A3=np.rint(R["C"]).astype(np.float64)
a3=np.rint(R["c"]).astype(np.float64)
ans=dict(A1=P[:,:6].astype(np.float64),a1=P[:,6].astype(np.float64),
         A2=Q[:,:6].astype(np.float64),a2=Q[:,6].astype(np.float64),
         A3=A3,a3=a3)
assert set(ans)=={"A1","a1","A2","a2","A3","a3"}
assert all(np.all(a==np.rint(a)) and np.max(np.abs(a))<=127 for a in ans.values())
np.savez("/work/answer.npz",**ans)

# Exact rational representations of all stored floats, for residual bounds.
def rat(a):
    a=np.asarray(a)
    return np.array([F.from_float(float(x)) for x in a.flat],dtype=object).reshape(a.shape)
def positive(a):
    return np.array([max(F(0),x) for x in a.flat],dtype=object).reshape(a.shape)
W1,b1,W2,b2,W3,b3=[rat(S[k]) for k in ("W1","b1","W2","b2","W3","b3")]
T,U=rat(R["T"]),rat(R["U"])
A1,a1,A2,a2,A3r,a3r=[rat(ans[k]) for k in ("A1","a1","A2","a2","A3","a3")]
sc=rat(S["out_scale"])

# Primitive hidden-unit upper bounds over x in [-4,4]^6.
X=np.full(6,F(4),dtype=object)
M1=positive(abs(A1)@X+a1)
M2=positive(positive(A2)@M1+a2)

# Exact real-arithmetic coefficient residual propagation.
d1=abs(W1-T@A1)@X+abs(b1-T@a1)
d2=abs(W2)@d1+abs(W2@T-U@A2)@M1+abs(b2-U@a2)
d3=abs(W3)@d2+abs(W3@U-sc[:,None]*A3r)@M2+abs(b3-sc*a3r)

# Conservative rounding allowance: 32 operations per affine neuron,
# using epsilon=2^-52, which is larger than unit roundoff.
g=F(32,2**52-32)
B1=abs(W1)@X+abs(b1)
r1=g*B1
B2=abs(W2)@((1+g)*B1)+abs(b2)
r2=g*B2
B3=abs(W3)@((1+g)*B2)+abs(b3)
r3=g*B3
candidate_scale_round=g*abs(sc)*(abs(A3r)@M2+abs(a3r))
total=d3+abs(W3)@(abs(W2)@r1+r2)+r3+candidate_scale_round

for k,a in ans.items():
    print(k,":\n",a)
print("Maximum absolute entry:",max(np.max(np.abs(a)) for a in ans.values()))
print("Exact-coefficient discrepancy bounds:",[float(v) for v in d3])
print("Bounds including conservative float64 roundoff:",[float(v) for v in total])
assert all(v < F(1,10**6) for v in total)
np.savez("/work/error_bounds.npz",
         real_arithmetic=np.array([float(v) for v in d3]),
         including_roundoff=np.array([float(v) for v in total]))
