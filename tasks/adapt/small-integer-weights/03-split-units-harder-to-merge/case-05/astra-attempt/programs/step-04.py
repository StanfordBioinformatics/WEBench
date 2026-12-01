# WHY: Write the algebraically recovered integer network and compute uniform error bounds from weights, not network evaluations.
import numpy as np
S = np.load("/work/source_weights.npz")
R = np.load("/work/recovered.npz")
A1 = R["Q1"][:,:6].astype(np.float64)
a1 = R["Q1"][:,6].astype(np.float64)
A2 = R["Q2"][:,:7].astype(np.float64)
a2 = R["Q2"][:,7].astype(np.float64)
A3 = np.rint(R["B3"]).astype(np.float64)
a3 = np.rint(R["c3"]).astype(np.float64)
candidate = dict(A1=A1,a1=a1,A2=A2,a2=a2,A3=A3,a3=a3)
for k,v in candidate.items():
    assert v.dtype == np.float64
    assert np.all(v == np.rint(v)) and np.max(np.abs(v)) <= 127
np.savez("/work/answer.npz", **candidate)

P1=np.zeros((9,7))
P1[np.arange(9),R["groups1"]]=R["s1"]
P2=np.zeros((10,7))
P2[np.arange(10),R["groups2"]]=R["s2"]
assert np.all(R["s1"]>0) and np.all(R["s2"]>0)
w1,b1,w2,b2,w3,b3 = (S[k] for k in ["W1","b1","W2","b2","W3","b3"])
out=S["out_scale"]

d1=w1-P1@A1; c1=b1-P1@a1
d2=w2@P1-P2@A2; c2=b2-P2@a2
d3=w3@P2-out[:,None]*A3; c3=b3-out*a3
print("Maximum affine reconstruction residuals:",
      max(np.max(np.abs(d1)),np.max(np.abs(c1))),
      max(np.max(np.abs(d2)),np.max(np.abs(c2))),
      max(np.max(np.abs(d3)),np.max(np.abs(c3))))

# gamma_32 conservatively covers each dot product and bias operation.
u=np.finfo(np.float64).eps/2
g=32*u/(1-32*u)
# Pad residual calculations for the arithmetic used to compute them.
D1=np.abs(d1)+g*(np.abs(w1)+P1@np.abs(A1))
C1=np.abs(c1)+g*(np.abs(b1)+P1@np.abs(a1))
D2=np.abs(d2)+g*(np.abs(w2)@P1+P2@np.abs(A2))
C2=np.abs(c2)+g*(np.abs(b2)+P2@np.abs(a2))
D3=np.abs(d3)+g*(np.abs(w3)@P2+np.abs(out[:,None]*A3))
C3=np.abs(c3)+g*(np.abs(b3)+np.abs(out*a3))

radius=np.full(6,4.0)
# These are uniform magnitude bounds over the whole box, not activations at inputs.
H1=np.abs(A1)@radius+np.abs(a1)
H2=np.abs(A2)@H1+np.abs(a2)
source_L1=np.abs(w1)@radius+np.abs(b1)
source_H1=(1+g)*source_L1
source_L2=np.abs(w2)@source_H1+np.abs(b2)
source_H2=(1+g)*source_L2
source_L3=np.abs(w3)@source_H2+np.abs(b3)

E1=D1@radius+C1+g*source_L1
E2=np.abs(w2)@E1+D2@H1+C2+g*source_L2
E3=(np.abs(w3)@E2+D3@H2+C3+g*source_L3
    +g*np.abs(out)*(np.abs(A3)@H2+np.abs(a3)))
# An extra factor of two covers rounding in the bound calculations.
E3*=2
print("Conservative uniform output error envelope:",E3)
print("Largest submitted entry magnitude:",max(np.max(np.abs(v)) for v in candidate.values()))
print("Shapes:",{k:v.shape for k,v in candidate.items()})
assert np.max(E3)<1e-6
np.savez("/work/weight_certificate.npz",P1=P1,P2=P2,error_envelope=E3,
         d1=d1,c1=c1,d2=d2,c2=c2,d3=d3,c3=c3)
