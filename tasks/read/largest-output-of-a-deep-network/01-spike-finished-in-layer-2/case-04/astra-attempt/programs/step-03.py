# WHY: Optimize the exact symbolic network identity over the whole box using LPs.
# No network is evaluated at a chosen input.
import pickle
import numpy as np
from fractions import Fraction as F
from scipy.optimize import linprog

with open("/work/symbolic.pkl","rb") as f:
    S=pickle.load(f)
out=S["output"]
atoms=S["atoms"]
top=[j for j in out if j>=12]
assert len(top)==1
a=top[0]
K=out[a]
assert K>0
q=atoms[a]
children=sorted(j for j in q if j>=12)
assert all(q[j]<0 for j in children)
assert all(all(t<12 for t in atoms[j]) for j in children)

c=np.array([float(out.get(i,F(0))) for i in range(12)])
c0=out.get(-1,F(0))
A=np.array([[float(atoms[j].get(i,F(0))) for i in range(12)] for j in children])
d=np.array([float(atoms[j].get(-1,F(0))) for j in children])
v=np.array([float(q.get(i,F(0))) for i in range(12)])
s=np.array([float(q[j]) for j in children])
q0=q.get(-1,F(0))

# y=max(L, L+K*q). Each negative hinge in q has an exact epigraph LP.
r0=linprog(-c,bounds=[(-1,1)]*12,method="highs")
n=len(children)
objective=np.concatenate((-(c+float(K)*v), -float(K)*s))
Aub=np.hstack((A,-np.eye(n)))
rub=linprog(objective,A_ub=Aub,b_ub=-d,
            bounds=[(-1,1)]*12+[(0,None)]*n,method="highs",
            options={"primal_feasibility_tolerance":1e-9,
                     "dual_feasibility_tolerance":1e-9})
print("affine branch:",r0.message)
print("affine branch optimum:",float(c0)-r0.fun)
print("hinge branch:",rub.message)
print("hinge branch optimum:",float(c0+K*q0)-rub.fun)
print("hinge branch witness:",repr(rub.x[:12]))
print("epigraph variables:",rub.x[12:])

# Rewrite q exactly using relu(g)=(g+abs(g))/2.
residual={j:val for j,val in q.items() if j<12}
beta={}
for j in children:
    beta[j]=-q[j]/2
    for t,val in atoms[j].items():
        value=residual.get(t,F(0))+q[j]*val/2
        if value:
            residual[t]=value
        else:
            residual.pop(t,None)
print("q after replacing hinges by absolute values:")
print("affine residual:",residual)
print("absolute-value penalties:",beta)
print("output scale:",K)
with open("/work/optimization.pkl","wb") as f:
    pickle.dump({"children":children,"beta":beta,"residual":residual,
                 "K":K,"lp0":r0,"lp1":rub},f)
