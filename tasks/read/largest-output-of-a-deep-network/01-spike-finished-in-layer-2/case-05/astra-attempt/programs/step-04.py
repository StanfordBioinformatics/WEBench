# WHY: Globally optimize the reduced network over the whole box via LP, with an exact rational upper-bound certificate.
import pickle
import numpy as np
import sympy as sp
from scipy.optimize import linprog

with open("/work/symbolic.pkl","rb") as f:
    S=pickle.load(f)
nodes,y=S["nodes"],S["output"]
Q=lambda v: sp.Rational(v.numerator,v.denominator)
top=[j for j in y if j>=12]
assert len(top)==1
r=top[0]
K=Q(y[r])
assert K>0
g=nodes[r]
children=sorted(j for j in g if j>=12)
assert len(children)==12
assert all(g[j]<0 for j in children)
assert all(all(k<12 for k in nodes[j]) for j in children)
A=sp.Matrix([[Q(nodes[j].get(i,0)) if i in nodes[j] else 0 for i in range(12)] for j in children])
b=sp.Matrix([Q(nodes[j].get(-1,0)) if -1 in nodes[j] else 0 for j in children])
d=sp.Matrix([-Q(g[j])/2 for j in children])
a=sp.Matrix([Q(y[i]) if i in y else 0 for i in range(12)])
c=Q(y[-1])
ga=sp.Matrix([Q(g[i]) if i in g else 0 for i in range(12)])
H=Q(g[-1])-(d.T*b)[0]
residual=ga-A.T*d
print("L1 residual affine slope:",list(residual))
assert residual==sp.zeros(12,1)
print("Reduced form: c + a.x + K*ReLU(H - sum_i d_i*abs(A_i.x+b_i))")
print("K =",K,"H =",H,"c =",c)
print("det(A) =", A.det())

# Global tent-branch LP: maximize c + K*H + a.x - K*d.u,
# subject to u >= A*x+b, u >= -(A*x+b), and x in the full box.
Af=np.array(A,dtype=float)
bf=np.array(b,dtype=float).ravel()
df=np.array(d,dtype=float).ravel()
af=np.array(a,dtype=float).ravel()
obj=np.r_[-af,float(K)*df]
Aub=np.block([[Af,-np.eye(12)],[-Af,-np.eye(12)]])
bub=np.r_[-bf,bf]
lp=linprog(obj,A_ub=Aub,b_ub=bub,bounds=[(-1,1)]*12+[(0,None)]*12,method="highs")
print("LP status:",lp.message)
assert lp.success
print("LP global tent bound:",float(c+K*H)-lp.fun)
print("LP maximiser:",lp.x[:12])

# Exact primal-dual certificate for the same global LP.
xc=-A.inv()*b
lam=A.T.inv()*a
assert all(-1<=v<=1 for v in xc)
assert all(abs(lam[i])<=K*d[i] for i in range(12))
Mt=c+(a.T*xc)[0]+K*H
Mb=c+sum(abs(v) for v in a)
print("Exact tent optimum:",Mt,"=",float(Mt))
print("Exact affine-branch maximum:",Mb,"=",float(Mb))
print("Largest dual slope / penalty:",max(float(abs(lam[i])/(K*d[i])) for i in range(12)))
print("Exact maximiser:",list(xc))
print("Strictly within box:",all(-1<v<1 for v in xc))
assert Mt>Mb
x=np.array(xc,dtype=np.float64).ravel()
maximum=np.array([float(Mt)],dtype=np.float64)
np.savez("/work/answer.npz",maximiser=x,maximum=maximum)
with open("/work/certificate.txt","w") as f:
    f.write(f"K={K}\nH={H}\nc={c}\nA={A}\nb={b}\nd={d}\na={a}\n")
    f.write(f"x={xc}\nlambda={lam}\nM_tent={Mt}\nM_affine={Mb}\n")
