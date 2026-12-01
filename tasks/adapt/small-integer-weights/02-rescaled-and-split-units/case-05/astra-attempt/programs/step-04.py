# WHY: Save the algebraically recovered integer network and bound error using weights only, not sampled behavior.
import numpy as np
from fractions import Fraction as F

S=np.load("/work/source_weights.npz")
R1=np.load("/work/reduced1.npz")
R2=np.load("/work/reduced2.npz")
A1=R2["U"][:,:-1].astype(np.float64)
a1=R2["U"][:,-1].astype(np.float64)
A2=R2["V"][:,:-1].astype(np.float64)
a2=R2["V"][:,-1].astype(np.float64)
A3=np.rint(R2["B3"]).astype(np.float64)
a3=np.rint(R2["b3"]).astype(np.float64)
ans=dict(A1=A1,a1=a1,A2=A2,a2=a2,A3=A3,a3=a3)
assert all(np.all(x==np.rint(x)) and np.max(abs(x))<=127 for x in ans.values())
np.savez("/work/answer.npz",**ans)

G1=np.zeros((11,7))
for j,g in enumerate([[0],[1,8],[2],[3,10],[4,6,9],[5],[7]]):
    G1[g,j]=1
G2=np.eye(7)[R2["groups"]]
E1=R1["scales"][:,None]*G1
E2=R2["t"][:,None]*G2

# Fraction arithmetic gives exact residuals of the stored float64 weights.
def Q(a):
    return np.vectorize(lambda x:F(float(x)),otypes=[object])(np.asarray(a))
qW1,qb1,qW2,qb2,qW3,qb3,qo=map(Q,[S["W1"],S["b1"],S["W2"],S["b2"],S["W3"],S["b3"],S["out_scale"]])
qA1,qa1,qA2,qa2,qA3,qa3=map(Q,[A1,a1,A2,a2,A3,a3])
qE1,qE2=map(Q,[E1,E2])
dW1=qW1-qE1@qA1
db1=qb1-qE1@qa1
dW2=qW2@qE1-qE2@qA2
db2=qb2-qE2@qa2
dW3=qW3@qE2-qo[:,None]*qA3
db3=qb3-qo*qa3

# These are interval upper bounds, not activations at any input.
H1=4*np.sum(abs(qA1),axis=1)+abs(qa1)
H2=abs(qA2)@H1+abs(qa2)
e1=4*np.sum(abs(dW1),axis=1)+abs(db1)
e2=abs(qW2)@e1+abs(dW2)@H1+abs(db2)
e3=abs(qW3)@e2+abs(dW3)@H2+abs(db3)
print("Maximum exact weight-identity residuals:")
for name,d in zip(["W1","b1","W2-effective","b2","W3-effective","b3"],[dW1,db1,dW2,db2,dW3,db3]):
    print(name,float(np.max(abs(d))))
print("Uniform real-arithmetic output error bound:",np.array(e3,dtype=float))

# Conservative standard float64 forward-rounding bounds for affine layers.
u=F(1,2**53)
def gamma(n): return n*u/(1-n*u)
m1=4*np.sum(abs(qW1),axis=1)+abs(qb1)
f1=gamma(14)*m1
m2=abs(qW2)@(m1+f1)+abs(qb2)
f2=abs(qW2)@f1+gamma(24)*m2
m3=abs(qW3)@(m2*(1+gamma(24)))+abs(qb3)
f3=abs(qW3)@f2+gamma(20)*m3
candidate_scale_rounding=u*abs(qo)*(abs(qA3)@H2+abs(qa3))
total=e3+f3+candidate_scale_rounding
print("Uniform error bound including float64 rounding:",np.array(total,dtype=float))
assert all(z<F(1,10**6) for z in total)
for k,v in ans.items():
    print(k,v)
print("Saved /work/answer.npz; largest absolute entry:",max(np.max(abs(v)) for v in ans.values()))
