# WHY: Save the weight-derived integer network and bound its discrepancy over [-4,4]^6.
import numpy as np
from fractions import Fraction

g = np.load("/work/gauge.npz")
A1 = np.rint(g["P1"][:,:6])
a1 = np.rint(g["P1"][:,6])
A2 = np.rint(g["P2"][:,:7])
a2 = np.rint(g["P2"][:,7])
A3 = np.rint(g["P3"])
a3 = np.rint(g["p3"])
answer = dict(A1=A1, a1=a1, A2=A2, a2=a2, A3=A3, a3=a3)
for k, v in answer.items():
    assert v.dtype == np.float64
    assert np.all(v == np.rint(v))
    assert np.max(np.abs(v)) <= float(W["weight_bound"][0])
assert np.all(g["d1"] > 0) and np.all(g["d2"] > 0)
np.savez("/work/answer.npz", **answer)

# All calculations below are exact rational weight/interval calculations.
def q(a):
    a = np.asarray(a)
    return np.array([Fraction(float(t)) for t in a.flat],
                    dtype=object).reshape(a.shape)

I1, c1, I2, c2, I3, c3 = map(q, (A1,a1,A2,a2,A3,a3))
S1, b1, S2, b2, S3, b3 = map(q, (
    W["W1"],W["b1"],W["W2"],W["b2"],W["W3"],W["b3"]))
d1, d2, out = map(q, (g["d1"],g["d2"],W["out_scale"]))

# Uniform activation envelopes, not activations at any particular input.
U1 = 4*np.abs(I1).sum(axis=1) + np.abs(c1)
U2 = np.abs(I2) @ U1 + np.abs(c2)

# Conservative allowance for up to 64 float64 rounding operations per affine layer.
u = Fraction(1, 2**53)
gamma = 64*u/(1-64*u)
R1 = S1-d1[:,None]*I1
r1 = b1-d1*c1
E1 = 4*np.abs(R1).sum(axis=1)+np.abs(r1)
E1 += gamma*(4*np.abs(S1).sum(axis=1)+np.abs(b1))

R2 = S2*d1[None,:]-d2[:,None]*I2
r2 = b2-d2*c2
E2 = np.abs(S2)@E1 + np.abs(R2)@U1 + np.abs(r2)
E2 += gamma*(np.abs(S2)@(d1*U1+E1)+np.abs(b2))

R3 = S3*d2[None,:]-out[:,None]*I3
r3 = b3-out*c3
E3 = np.abs(S3)@E2 + np.abs(R3)@U2 + np.abs(r3)
E3 += gamma*(np.abs(S3)@(d2*U2+E2)+np.abs(b3))
E3 += gamma*np.abs(out)*(np.abs(I3)@U2+np.abs(c3))

print("Saved /work/answer.npz")
print("Maximum integer magnitude:", max(np.max(np.abs(v)) for v in answer.values()))
print("Uniform absolute-error bounds including rounding:", [float(v) for v in E3])
assert all(v < Fraction(1, 10**6) for v in E3)
