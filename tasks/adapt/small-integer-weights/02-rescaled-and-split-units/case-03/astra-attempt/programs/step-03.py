# WHY: Write the integer network derived solely from weights and bound algebraic and float64 errors over [-4,4]^7.
import numpy as np
D = np.load("/work/source_weights.npz")
R = np.load("/work/reduced.npz")
A1 = R["R1"][:,:-1].astype(np.float64)
a1 = R["R1"][:,-1].astype(np.float64)
A2 = R["R2"][:,:-1].astype(np.float64)
a2 = R["R2"][:,-1].astype(np.float64)
A3 = np.rint(R["C3"]).astype(np.float64)
a3 = np.rint(R["c3"]).astype(np.float64)
answer = dict(A1=A1, a1=a1, A2=A2, a2=a2, A3=A3, a3=a3)
assert all(np.all(v == np.rint(v)) and np.max(np.abs(v)) <= 127 for v in answer.values())
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
print("Maximum entry magnitude:", max(np.max(np.abs(v)) for v in answer.values()))
print("A3 rounding residual:", np.max(np.abs(R["C3"]-A3)))
print("a3 rounding residual:", np.max(np.abs(R["c3"]-a3)))

# Positive maps from primitive hidden units to source hidden units.
ld = np.longdouble
T1 = np.zeros((10,8), dtype=ld)
T2 = np.zeros((7,5), dtype=ld)
T1[np.arange(10),R["groups1"]] = R["s1"]
T2[np.arange(7),R["groups2"]] = R["s2"]
W1,b1,W2,b2,W3,b3,scale = [D[k].astype(ld) for k in
                           ["W1","b1","W2","b2","W3","b3","out_scale"]]
A1,a1,A2,a2,A3,a3 = [answer[k].astype(ld) for k in
                     ["A1","a1","A2","a2","A3","a3"]]
# Interval bounds, not evaluations at individual inputs.
H1 = np.maximum(0, a1 + 4*np.sum(np.abs(A1),axis=1))
H2 = np.maximum(0, a2 + np.maximum(A2,0) @ H1)
u = ld(2)**-53
gamma = lambda n: n*u/(1-n*u)
dW1,db1 = W1-T1@A1, b1-T1@a1
dW2,db2 = W2@T1-T2@A2, b2-T2@a2
dW3,db3 = W3@T2-scale[:,None]*A3, b3-scale*a3

# Small conservative padding covers longdouble bound-computation errors.
pad = ld("1e-12")
E1 = 4*np.sum(np.abs(dW1),axis=1)+np.abs(db1)
E1 += gamma(16)*(4*np.sum(np.abs(W1),axis=1)+np.abs(b1)) + pad
E2 = np.abs(W2)@E1 + np.abs(dW2)@H1 + np.abs(db2)
E2 += gamma(24)*(np.abs(W2)@(T1@H1+E1)+np.abs(b2)) + pad
EY = np.abs(W3)@E2 + np.abs(dW3)@H2 + np.abs(db3)
EY += gamma(16)*(np.abs(W3)@(T2@H2+E2)+np.abs(b3)) + pad
print("Maximum affine coefficient discrepancies, layers 1/2/3:",
      max(np.max(np.abs(dW1)),np.max(np.abs(db1))),
      max(np.max(np.abs(dW2)),np.max(np.abs(db2))),
      max(np.max(np.abs(dW3)),np.max(np.abs(db3))))
print("Output absolute-error bounds over [-4,4]^7:", EY)
assert np.max(EY) < ld("1e-6")
