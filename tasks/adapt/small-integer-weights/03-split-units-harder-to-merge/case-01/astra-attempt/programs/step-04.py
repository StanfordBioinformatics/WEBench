# WHY: Write the algebraically recovered integer network and bound transformation error using weights and the domain |x_i| <= 4, without evaluating inputs.
import numpy as np
S = np.load("/work/source_weights.npz")
R1 = np.load("/work/reduced_stage1.npz")
R2 = np.load("/work/reduced_stage2.npz")
P1, P2 = R2["P1"], R2["P2"]
A1, a1 = P1[:,:5].copy(), P1[:,5].copy()
A2, a2 = P2[:,:7].copy(), P2[:,7].copy()
A3 = np.rint(R2["C3"]).astype(np.float64)
a3 = np.rint(S["b3"]/S["out_scale"]).astype(np.float64)
answer = dict(A1=A1,a1=a1,A2=A2,a2=a2,A3=A3,a3=a3)
for name,v in answer.items():
    assert v.dtype == np.float64 and np.all(v == np.rint(v)) and np.max(np.abs(v)) <= 127
np.savez("/work/answer.npz", **answer)
for name, v in answer.items():
    print(name, "=", v)

g1, g2 = R1["group"], R2["group"]
s1, s2 = R1["s1"], R2["s2"]
D1 = np.column_stack([S["W1"],S["b1"]])-s1[:,None]*P1[g1]
eps1 = 4*np.abs(D1[:,:5]).sum(1)+np.abs(D1[:,5])
z1_upper = 4*np.abs(A1).sum(1)+np.abs(a1)
D2 = R1["B2"]-s2[:,None]*P2[g2]
eps2 = np.abs(S["W2"])@eps1 + np.abs(D2[:,:7])@z1_upper+np.abs(D2[:,7])
z2_upper = np.abs(A2)@z1_upper+np.abs(a2)
epsout = np.abs(S["W3"])@eps2 + np.abs(S["out_scale"])*(np.abs(R2["C3"]-A3)@z2_upper) + np.abs(S["b3"]-S["out_scale"]*a3)
print("Weight-residual output discrepancy estimate over [-4,4]^5:",epsout)
print("(This floating-point estimate does not itself certify all rounding errors.)")
