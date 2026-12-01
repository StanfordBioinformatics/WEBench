# WHY: Recover the Gaussian covariance from exact normalization constants using analytic moment equations.
import sys, numpy as np
sys.path.insert(0,'/work')
from gaussian_moments import MomentSystem
M=MomentSystem()
t=np.zeros(len(M.N))
def sigma(t):
    return M.Sigma0+np.einsum('k,kij->ij',t,M.N)
for it in range(100):
    v,J,rho=M.calc(t)
    r=v/M.v2-1
    J=J/M.v2[:,None]
    loss=float(r@r/2)
    if it%5==0 or np.max(np.abs(r))<1e-9:
        print("iteration",it,"loss",loss,"max rel residual",np.max(np.abs(r)),
              "min covariance eigenvalue",np.linalg.eigvalsh(sigma(t))[0])
    if np.max(np.abs(r))<1e-11:
        break
    step=np.linalg.lstsq(J,-r,rcond=1e-12)[0]
    slope=float(r@(J@step))
    alpha=1.0
    for ls in range(60):
        tt=t+alpha*step
        ev=np.linalg.eigvalsh(sigma(tt))
        if ev[0]>1e-12:
            vv,_,_=M.calc(tt)
            rr=vv/M.v2-1
            if float(rr@rr/2)<=loss+1e-4*alpha*slope:
                break
        alpha*=0.5
    if alpha<1e-10:
        print("Line search stalled; alpha",alpha)
        break
    t=tt
v,J,rho=M.calc(t)
Sigma=sigma(t)
C=M.covariance(t)
print("Final v2 maximum relative residual:",np.max(np.abs(v/M.v2-1)))
print("Recovered Sigma eigenvalues:",np.linalg.eigvalsh(Sigma))
print("Covariance of hidden variables eigenvalues:",np.linalg.eigvalsh(C))
np.savez('/work/recovered_moments.npz',t=t,Sigma=Sigma,C=C,var=v,J=J)
