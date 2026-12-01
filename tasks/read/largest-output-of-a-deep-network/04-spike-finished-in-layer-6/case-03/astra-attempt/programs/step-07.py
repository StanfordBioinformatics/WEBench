# WHY: Solve the two remaining global optimization problems and obtain an
# exact rational maximizer and dual certificate for the active-peak branch.
import numpy as np, pickle, sympy as sp
from scipy.optimize import linprog
d=pickle.load(open('/work/lpmodel.pkl','rb'))
m=pickle.load(open('/work/symbolic2.pkl','rb'))
t=pickle.load(open('/work/caps.pkl','rb'))

j=187+12
cap,pen=t['caps'][j]
weight=d['c'][d['ids'].index(j)]
base=m['output'][:13]
N=len(t['bounds'])
obj=np.zeros(N)
obj[:12]=-base[1:]
for v,w in pen.items(): obj[12+t['fids'].index(v)]=weight*w
res=linprog(obj,A_ub=t['A'],b_ub=t['b'],bounds=t['bounds'],method='highs',
            options={'primal_feasibility_tolerance':1e-9,
                     'dual_feasibility_tolerance':1e-9})
assert res.success, res.message
active_max=base[0]+weight*cap-res.fun
baseline_max=base[0]+np.sum(np.abs(base[1:]))
print("Baseline maximum:",repr(baseline_max))
print("Active-peak LP maximum:",repr(active_max))
print("LP witness:",res.x[:12])

# Exact affine-equality solution and an exact global upper-bound certificate.
R=lambda x: sp.Rational(float(x))
fids=sorted(pen)
F=t['F'][[t['fids'].index(v) for v in fids]]
A=sp.Matrix([[R(v) for v in row[1:]] for row in F])
b=sp.Matrix([-R(row[0]) for row in F])
print("Peak system shape and rank:", A.shape,A.rank())
solset=sp.linsolve((A,b))
assert len(solset)==1
xr=sp.Matrix(list(solset)[0])
assert not any(v.free_symbols for v in xr)
assert all(-1<=v<=1 for v in xr)
_, independent=A.T.rref()
Ai=A[list(independent),:]
slope=sp.Matrix([R(v) for v in base[1:]])
lam=Ai.T.inv()*slope
pen_exact=[R(weight*pen[fids[i]]) for i in independent]
assert all(abs(l)<=p for l,p in zip(lam,pen_exact))
Mr=R(base[0])+R(weight*cap)+(slope.T*xr)[0]
assert Mr>R(baseline_max)
print("Exact maximizer:",list(xr))
print("Exact maximum:",Mr, "=",float(Mr))
print("Largest |dual slope|/penalty:",max(float(abs(l)/p) for l,p in zip(lam,pen_exact)))
print("LP optimum agrees with exact certificate:",abs(float(Mr)-active_max))
x=np.array([float(v) for v in xr],dtype=np.float64)
np.savez('/work/answer.npz',maximiser=x,maximum=np.array([float(Mr)],dtype=np.float64))
pickle.dump(dict(x=xr,maximum=Mr,independent=independent,dual=lam,
                 main_fids=fids,main_penalties=pen,main_weight=weight,
                 main_cap=cap,baseline_max=baseline_max),
            open('/work/optimum_certificate.pkl','wb'))
