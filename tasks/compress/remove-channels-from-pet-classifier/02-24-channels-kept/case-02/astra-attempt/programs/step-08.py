# WHY: Measure algebraic reconstruction errors and constant-tensor sensitivity before exporting weights.
import numpy as np
B=np.load("/work/base.npz"); M=np.load("/work/final_geometry.npz")
Z=np.load("/work/locked_factor.npz")
V=Z["V"]; D=np.linalg.solve(M["L"],Z["D"])
H=np.linalg.solve(M["Q"].T,V.T).T
Anew=V@M["R"]
betanew=V@M["bo"]
delta=M["S"].sum(axis=1)-D.sum(axis=1)
print("constant tensor discrepancy unweighted / downstream",
      np.linalg.norm(delta),np.linalg.norm(M["L"]@delta))
print("constant tensor source unweighted / downstream",
      np.linalg.norm(M["S"].sum(axis=1)),np.linalg.norm(M["L"]@M["S"].sum(axis=1)))
print("mixing row sum range",H.sum(axis=1).min(),H.sum(axis=1).max())
print("student centered-bias quantiles",np.quantile(betanew,[0,.25,.5,.75,1]))
print("student filter/output norm quantiles",np.quantile(np.linalg.norm(Anew,axis=1),[0,.5,1]),
      np.quantile(np.linalg.norm(D,axis=0),[0,.5,1]))
target=B["F"]@B["A"]
approx=D@Anew
for name,L in (("fc1",np.eye(128)),("downstream metric",M["L"]),("linear fc2",B["C"])):
    err=np.linalg.norm(L@(target-approx))/np.linalg.norm(L@target)
    print(name,"relative linear parameter-product error",err)
# Validate the derivative of the final weight objective.
from pathlib import Path
exec(Path("/work/final_factor_extended.py").read_text())
p=FinalFactorization(M["Q"],M["Sm"],M["E"],ridge=.0015)
x=Z["raw"].copy(); value,grad=p.evaluate(x)
for j in (23,1467,2981):
    e=1e-6; xp=x.copy(); xm=x.copy(); xp[j]+=e; xm[j]-=e
    fd=(p.evaluate(xp)[0]-p.evaluate(xm)[0])/(2*e)
    print("gradient check",j,grad[j],fd)
