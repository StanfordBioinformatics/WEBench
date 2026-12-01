# WHY: Solve equations derived solely from the supplied population moments and weights.
import sys, time
sys.path.insert(0,"/work")
import moments as M
import numpy as np
from scipy.optimize import least_squares
start=time.time()
model=M.Model(order=80)
result=least_squares(model.fun,np.zeros(len(M.unknown)),jac=model.jac,
                     bounds=(-0.999999999,0.999999999),
                     xtol=1e-13,ftol=1e-13,gtol=1e-13,
                     max_nfev=600,verbose=1)
q=result.x
S=M.sigma(q)
r=M.rbase+M.R@q
print("elapsed",time.time()-start,"evaluations",result.nfev)
print("scaled residual norm/max",np.linalg.norm(result.fun),np.max(np.abs(result.fun)))
print("correlation range",r.min(),r.max())
print("whitened covariance eigenvalues",np.linalg.eigvalsh(M.whitened(q)))
print("covariance eigenvalues",np.linalg.eigvalsh(S))
print("Sigma:\n",S)
np.savez("/work/solution.npz",q=q,Sigma=S,mu=M.L["mu"],residual=result.fun)
np.savez("/work/answer.npz",mu=np.asarray(M.L["mu"],dtype=np.float64),
         Sigma=np.asarray((S+S.T)/2,dtype=np.float64))
