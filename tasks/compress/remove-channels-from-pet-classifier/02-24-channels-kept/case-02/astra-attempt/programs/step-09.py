# WHY: Add a fixed constant-tensor regularizer, then optimize and select solely by the resulting weight objective.
import numpy as np, time
from pathlib import Path
from scipy.optimize import minimize
exec(Path("/work/factor.py").read_text())
text=Path("/work/final_factor_extended.py").read_text()
# The p=0 term is represented by a constant in the polynomial Gram matrix.
text=text.replace("y=np.zeros_like(x); dy=np.zeros_like(x)",
                  "y=np.full_like(x,0.1); dy=np.zeros_like(x)")
Path("/work/export_factor_objective.py").write_text(text)
exec(text)
M=np.load("/work/final_geometry.npz"); old=np.load("/work/locked_factor.npz")
p=FinalFactorization(M["Q"],M["Sm"],M["E"],ridge=.0015)
best=None; start=time.time()
for seed in range(33):
    x0=old["V"].ravel() if seed==0 else init_centers(M["Q"],M["Sm"],300+seed).ravel()
    res=minimize(p.evaluate,x0,jac=True,method="L-BFGS-B",
                 options={"maxiter":900,"ftol":4e-13,"gtol":4e-8,"maxcor":30})
    loss,V,D,errs=p.evaluate(res.x,details=True)
    if best is None or loss<best[0]:
        best=(loss,V,D,res.x,seed)
        print("new best",seed,"objective",loss/p.const,flush=True)
res=minimize(p.evaluate,best[3],jac=True,method="L-BFGS-B",
             options={"maxiter":1500,"ftol":4e-15,"gtol":3e-9,"maxcor":40})
loss,V,D,errs=p.evaluate(res.x,details=True)
np.savez("/work/export_factor.npz",V=V,D=D,loss=loss,constant=p.const,raw=res.x,seed=best[4])
delta=M["Sm"].sum(axis=1)-D.sum(axis=1)
print("final objective",loss/p.const)
print("constant tensor discrepancy",np.linalg.norm(delta))
print("other tensor residuals",errs)
print("seconds",round(time.time()-start,2))
