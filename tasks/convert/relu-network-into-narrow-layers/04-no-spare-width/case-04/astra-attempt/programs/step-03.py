# WHY: Symbolically reduce the second ReLU layer; use interval bounds only to remove fixed-sign units.
import numpy as np
import sympy as s
D=np.load("/work/source_weights.npz")
M=lambda k:s.Matrix(D[k]).applyfunc(lambda v:s.Rational(float(v)))
W3,b3=M("src_W3"),M("src_b3")
# Coordinates w = (|p0|,...,|p4|,p1,p2,t), t=5-x1/2-x4.
B=s.Matrix([
[-2,0,-4,0,-2,0,0,0],
[-8,0,0,0,0,0,8,0],
[0,4,8,0,4,0,0,0],
[0,-1,2,0,0,0,-1,0],
[8,0,0,-8,0,8,0,0],
[0,-2,-4,0,-2,0,0,0],
[0,-16,0,-16,0,0,8,0],
[0,0,0,0,0,0,0,4],
[0,0,0,0,0,0,0,1],
[1,0,0,0,s.Rational(1,2),0,0,0],
[-1,0,0,1,0,-1,0,0],
[8,0,0,0,0,0,-8,0],
[0,0,0,0,0,-4,0,2],
[0,0,0,0,0,2,0,-1],
[0,0,0,0,0,0,0,2]])
e=s.Matrix([64,10,-12,s.Rational(-9,4),-2,6,-34,0,s.Rational(-5,2),s.Rational(1,4),s.Rational(1,4),-10,s.Rational(-11,2),s.Rational(11,4),s.Rational(-17,2)])
# Verify against the reduction computed directly from the source weights.
R=np.load("/work/reduced1.npz")
P=s.Matrix(R["P"]).applyfunc(lambda v:s.Rational(float(v)))
d=s.Matrix(R["d"]).applyfunc(lambda v:s.Rational(float(v)))
lin=s.Matrix.vstack(P[1,:],P[2,:],s.Matrix([[0,s.Rational(-1,2),0,0,-1]]))
offset=s.Matrix([d[1],d[2],5])
assert B[:,:5]==s.Matrix(R["H"])
assert B[:,5:]*lin==s.Matrix(R["F"])
assert B[:,5:]*offset+e==s.Matrix(R["e"])
wl=np.array([0,0,0,0,0,-1.5,-5.25,1])
wh=np.array([3.5,1.5,5.25,2.75,3,1.5,3.75,6])
Bn=np.array(B,float); en=np.array(e,float).ravel()
lb=np.maximum(Bn,0)@wl+np.minimum(Bn,0)@wh+en
ub=np.maximum(Bn,0)@wh+np.minimum(Bn,0)@wl+en
print("second preactivation bounds:", list(enumerate(zip(lb,ub))))
base_ids=[1,2,4,12,3,8,14]
scales=[8,4,8,2,1,1,2]
R2=s.Matrix.vstack(*[B[i,:]/a for i,a in zip(base_ids,scales)])
d2=s.Matrix([e[i]/a for i,a in zip(base_ids,scales)])
C2=s.zeros(15,7); T2=s.zeros(15,8); t2=s.zeros(15,1)
for i in range(15):
    if ub[i]<=0: continue
    if lb[i]>=0:
        T2[i,:]=B[i,:]; t2[i]=e[i]; continue
    for k in range(7):
        nz=next(j for j in range(8) if R2[k,j]!=0)
        a=B[i,nz]/R2[k,nz]
        if B[i,:]==a*R2[k,:] and e[i]==a*d2[k]:
            C2[i,k]=abs(a)/2
            T2[i,:]=a*R2[k,:]/2
            t2[i]=a*d2[k]/2
            break
    else: raise RuntimeError(i)
H3=W3*C2; F3=W3*T2; e3=W3*t2+b3
print("r = R2 w + d2")
for i in range(7): print(i,list(R2[i,:]),d2[i])
print("third preactivation = H3 |r| + F3 w + e3")
for i in range(5): print(i,"H3",list(H3[i,:]),"F3",list(F3[i,:]),"e3",e3[i])
print("F3 rank",F3.rank(),"row basis",F3.rowspace())
np.savez("/work/reduced2.npz",
 **{k:np.array(v,float) for k,v in dict(B=B,e=e,lin=lin,offset=offset,R2=R2,d2=d2,C2=C2,T2=T2,t2=t2,H3=H3,F3=F3,e3=e3).items()},
 wl=wl,wh=wh)
