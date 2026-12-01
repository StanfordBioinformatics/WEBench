# WHY: Compare weight-derived class directions, channel connectivity, and RGB filter sums.
# These are tensor products, not activations or outputs for any input.
import numpy as np
from scipy.special import ndtr
w=np.load("/work/weights.npz")
F=w["fc2_w"]
H=w["fc1_w"]
B=[]
for l in range(1,7):
    a=w[f"conv{l}_w"].sum(axis=(2,3))
    if l==4:
        z=np.zeros((96,96))
        for g in range(4):
            z[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=np.eye(96)+z
    B.append(a)
def cos(a):
    return a@a.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1))
for tag,a in [("head product",F@H),("positive-head product",np.maximum(F,0)@np.maximum(H,0)),
              ("centered head",F-F.mean(axis=0))]:
    print(tag,"\n",np.round(cos(a),3))
for gate in ["all","half","bias1","bias2","positive"]:
    d=F@H
    for l in range(6,0,-1):
        a=B[l-1]
        if gate.startswith("bias"):
            s=float(gate[-1])
            b=w[f"conv{l}_b"]
            norms=np.linalg.norm(w[f"conv{l}_w"].reshape(len(b),-1),axis=1)
            q=ndtr(b/(s*norms+1e-10))
            d=d*q
        elif gate=="half" and l!=4:
            d=d*.5
        if gate=="positive":
            d=np.maximum(d,0)
        d=d@a
    d-=d.mean(axis=0)
    print(gate,"RGB product",np.round(d,4))
print("conv1: bias; RGB sums; norm; spatial-constant energy fraction")
c=w["conv1_w"]
for i in range(32):
    s=c[i].sum(axis=(1,2)); n=np.linalg.norm(c[i])
    print(i,round(float(w["conv1_b"][i]),3),np.round(s,3),
          round(float(n),3),round(float(np.dot(s,s)/(15*n*n)),3))
