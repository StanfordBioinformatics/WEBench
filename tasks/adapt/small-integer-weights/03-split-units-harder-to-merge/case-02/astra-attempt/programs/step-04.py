# WHY: Write the integer network and certify a uniform error bound using weights and domain bounds only.
import numpy as np
from fractions import Fraction as F

s = np.load("/work/source_weights.npz")
p = np.load("/work/primitive.npz")
A1 = p["D1"][:,:-1].astype(np.float64)
a1 = p["D1"][:,-1].astype(np.float64)
A2 = p["D2"][:,:-1].astype(np.float64)
a2 = p["D2"][:,-1].astype(np.float64)
A3 = np.rint(p["B3"]).astype(np.float64)
a3 = np.rint(p["c3"]).astype(np.float64)
answer = dict(A1=A1,a1=a1,A2=A2,a2=a2,A3=A3,a3=a3)
assert all(np.all(v == np.rint(v)) and np.max(np.abs(v)) <= 127 for v in answer.values())
np.savez("/work/answer.npz", **answer)

def exact(a):
    a = np.asarray(a)
    return np.array([F(float(x)) for x in a.flat], dtype=object).reshape(a.shape)
def positive(a):
    return np.array([max(F(0),x) for x in a.flat],dtype=object).reshape(a.shape)

W1,b1,W2,b2,W3,b3,scale = [exact(s[k]) for k in
    ("W1","b1","W2","b2","W3","b3","out_scale")]
Q1,c1,Q2,c2,Q3,c3 = [exact(answer[k]) for k in ("A1","a1","A2","a2","A3","a3")]
M1,M2 = exact(p["M"]),exact(p["M2"])
box = np.array([F(4)]*6,dtype=object)

# Bounds on candidate hidden coordinates, not evaluations at individual inputs.
U1 = positive(abs(Q1) @ box + c1)
U2 = positive(positive(Q2) @ U1 + c2)

# Exact rational residual propagation through positive duplication/scaling maps.
E1 = abs(W1-M1@Q1)@box + abs(b1-M1@c1)
E2 = abs(W2)@E1 + abs(W2@M1-M2@Q2)@U1 + abs(b2-M2@c2)
E3 = abs(W3)@E2 + abs(W3@M2-scale[:,None]*Q3)@U2 + abs(b3-scale*c3)

# Conservative binary64 forward-roundoff bounds (32 rounding steps per affine map).
u = F(1,2**53)
gamma = 32*u/(1-32*u)
T1 = abs(W1)@box + abs(b1)
r1 = gamma*T1
T2 = abs(W2)@(T1+r1) + abs(b2)
r2 = gamma*T2
T3 = abs(W3)@(T2+r2) + abs(b3)
r3 = gamma*T3
fp = abs(W3)@(abs(W2)@r1+r2) + r3
output_scale_roundoff = u*abs(scale)*(abs(Q3)@U2+abs(c3))
total = E3+fp+output_scale_roundoff
print("Maximum integer magnitude:", max(np.max(abs(v)) for v in answer.values()))
print("Exact-parameter discrepancy bounds:", np.array(E3,dtype=float))
print("Source roundoff bounds:", np.array(fp,dtype=float))
print("Total uniform discrepancy bounds:", np.array(total,dtype=float))
assert all(t < F(1,10**6) for t in total)
with open("/work/certificate.txt","w") as f:
    f.write("Uniform discrepancy bounds, including conservative binary64 roundoff:\n")
    for t in total:
        f.write(str(t)+"\n")
        f.write("approx "+str(float(t))+"\n")

# Generate grid inputs for an independent EXECUTE check; no network is run here.
inputs = np.array([
    [0,0,0,0,0,0],
    [4,4,4,4,4,4],
    [-4,-4,-4,-4,-4,-4],
    [4,-4,4,-4,4,-4],
    [-4,4,-4,4,-4,4],
    [4,4,-4,-4,4,-4],
    [-4,-4,4,4,-4,4],
    [0.25,-0.5,1.75,-2.25,3.5,-3.75],
], dtype=np.float64)
np.save("/work/check_inputs.npy", inputs)
print("Saved /work/answer.npz and /work/certificate.txt")
