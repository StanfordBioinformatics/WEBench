# WHY: Produce an exact global optimization certificate and its feasible witness.
# The certificate bounds both branches of the symbolic identity over the full box.
import pickle
import numpy as np
import sympy as sp
from fractions import Fraction as F

with open("/work/symbolic.pkl","rb") as f:
    S=pickle.load(f)
with open("/work/optimization.pkl","rb") as f:
    O=pickle.load(f)
def rat(v):
    v=F(v)
    return sp.Rational(v.numerator,v.denominator)

out=S["output"]
atoms=S["atoms"]
children=O["children"]
A=sp.Matrix([[rat(atoms[j].get(i,0)) for i in range(12)] for j in children])
d=sp.Matrix([rat(atoms[j].get(-1,0)) for j in children])
c=sp.Matrix([rat(out.get(i,0)) for i in range(12)])
c0=rat(out.get(-1,0))
K=rat(O["K"])
assert set(O["residual"])=={-1}
delta=rat(O["residual"][-1])
penalty=sp.Matrix([K*rat(O["beta"][j]) for j in children])

# The residual constraints A*x+d=0 give a feasible primal witness.
xstar=A.inv()*(-d)
assert all(-1<=t<=1 for t in xstar)
assert A*xstar+d==sp.zeros(12,1)

# Dual certificate: c=A.T*u and |u_i|<=penalty_i imply
# L(x)+K*q(x) <= c0+K*delta-u.T*d everywhere.
u=A.T.inv()*c
assert A.T*u==c
margins=[penalty[i]-abs(u[i]) for i in range(12)]
assert all(t>0 for t in margins)
M1=sp.simplify(c0+K*delta-(u.T*d)[0])
M0=c0+sum(abs(t) for t in c)
assert M1>M0

print("exact maximiser:",list(xstar))
print("exact affine-branch bound:",M0)
print("exact global maximum:",M1)
print("maximum float64:",float(M1))
print("minimum dual inequality margin:",min(margins))
print("maximiser float64:",[float(t) for t in xstar])
np.savez("/work/answer.npz",
         maximiser=np.array([float(t) for t in xstar],dtype=np.float64),
         maximum=np.array([float(M1)],dtype=np.float64))
with open("/work/certificate.txt","w") as f:
    f.write("Global symbolic reduction and rational dual certificate\n")
    f.write("A="+str(A)+"\nd="+str(d)+"\n")
    f.write("c="+str(c)+"\nc0="+str(c0)+"\n")
    f.write("K="+str(K)+"\ndelta="+str(delta)+"\n")
    f.write("penalty="+str(penalty)+"\nu="+str(u)+"\n")
    f.write("xstar="+str(xstar)+"\nM0="+str(M0)+"\nM="+str(M1)+"\n")
