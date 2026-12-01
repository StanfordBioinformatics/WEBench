# WHY: Refine the parameter-only factorization with additional fixed outer-product penalties and select its lowest objective.
import numpy as np, time
from pathlib import Path
from scipy.optimize import minimize
exec(Path("/work/factor.py").read_text())
text=Path("/work/final_factor.py").read_text()
text=text.replace("POWERS=((2,1/3),(4,1/30),(6,1/100))",
                  "POWERS=((2,1/3),(4,1/30),(6,1/100),(8,1/250),(10,1/500),(12,1/900),(14,1/1400),(16,1/2000))")
Path("/work/final_factor_extended.py").write_text(text)
exec(text)
G=np.load("/work/final_geometry.npz")
problem=FinalFactorization(G["Q"],G["Sm"],G["E"],ridge=.0015)
previous=np.load("/work/final_factor_best.npz")
best=None; start=time.time()
for seed in range(49):
    x0=previous["V"].ravel() if seed==0 else init_centers(G["Q"],G["Sm"],100+seed).ravel()
    res=minimize(problem.evaluate,x0,jac=True,method="L-BFGS-B",
                 options={"maxiter":1000,"ftol":5e-13,"gtol":4e-8,"maxcor":30})
    loss,V,D,errs=problem.evaluate(res.x,details=True)
    if best is None or loss<best[0]:
        best=(loss,V,D,res.x,errs,seed)
        print("new best",seed,"relative objective",loss/problem.const,
              "iterations",res.nit,"seconds",round(time.time()-start,2),flush=True)
# Tight final optimization of the best weight-only solution.
res=minimize(problem.evaluate,best[3],jac=True,method="L-BFGS-B",
             options={"maxiter":1500,"ftol":5e-15,"gtol":3e-9,"maxcor":40})
loss,V,D,errs=problem.evaluate(res.x,details=True)
np.savez("/work/locked_factor.npz",loss=loss,V=V,D=D,raw=res.x,seed=best[5],
         constant=problem.const)
print("final relative objective",loss/problem.const)
print("tensor residuals",errs)
print("total seconds",round(time.time()-start,2))
