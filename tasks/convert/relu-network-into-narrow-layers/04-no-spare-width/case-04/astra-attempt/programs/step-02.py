# WHY: Derive exact first-layer identities and box bounds using weights only.
import numpy as np
import sympy as s
D=np.load("/work/source_weights.npz")
M=lambda k:s.Matrix(D[k]).applyfunc(lambda v:s.Rational(float(v)))
W1,b1,W2,b2=[M(k) for k in ["src_W1","src_b1","src_W2","src_b2"]]
lo,hi=D["box_lo"],D["box_hi"]
B=D["src_W1"]
lower=np.maximum(B,0)@lo+np.minimum(B,0)@hi+D["src_b1"]
upper=np.maximum(B,0)@hi+np.minimum(B,0)@lo+D["src_b1"]
print("first preactivation interval bounds:",list(zip(lower,upper)))
P=s.Matrix([[2,1,0,-1,0],[1,1,0,0,0],[0,1,1,0,-1],[1,1,0,s.Rational(1,2),0],[0,1,0,1,0]])
d=s.Matrix([s.Rational(-5,2),s.Rational(-3,2),s.Rational(-9,4),s.Rational(-7,4),-1])
C=s.zeros(12,5); T=s.zeros(12,5); t=s.zeros(12,1)
for i in range(12):
    if upper[i]<=0: continue
    if lower[i]>=0:
        T[i,:]=W1[i,:]; t[i]=b1[i]; continue
    for k in range(5):
        nz=next(j for j in range(5) if P[k,j]!=0)
        a=W1[i,nz]/P[k,nz]
        if W1[i,:]==a*P[k,:] and b1[i]==a*d[k]:
            C[i,k]=abs(a)/2
            T[i,:]=a*P[k,:]/2
            t[i]=a*d[k]/2
            break
    else: raise RuntimeError(i)
H=W2*C; F=W2*T; e=W2*t+b2
print("z2 = H |P x+d| + F x + e")
print("P =",P,"d =",d.T)
for i in range(15):
    print(i, "H",list(H[i,:]),"F",list(F[i,:]),"e",e[i])
print("F rank",F.rank(),"row basis",F.rowspace())
np.savez("/work/reduced1.npz",
         **{k:np.array(v).astype(float) for k,v in
            dict(P=P,d=d,C=C,T=T,t=t,H=H,F=F,e=e).items()})
