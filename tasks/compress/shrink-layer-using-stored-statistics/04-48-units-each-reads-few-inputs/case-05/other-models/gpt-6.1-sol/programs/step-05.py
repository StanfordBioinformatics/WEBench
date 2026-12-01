# WHY: Solve supplied population-moment equations, then compute the analytically optimal compression spectrum.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys, numpy as np
from scipy.linalg import solve_triangular
sys.path.insert(0,"/work")
import moments as M
q=np.zeros(M.N.shape[0])
lam=1e-4
for it in range(250):
    r,J=M.evaluate(q)
    cost=float(r@r/2)
    S=M.sigma(q)
    if it%5==0 or np.max(abs(r))<1e-10:
        print("iteration",it,"resnorm",np.linalg.norm(r),
              "maxres",np.max(abs(r)),"min_eig",np.linalg.eigvalsh(S)[0],
              "damping",lam)
    if np.max(abs(r))<1e-11:
        break
    accepted=False
    for trial in range(20):
        p=np.linalg.solve(J.T@J+lam*np.eye(len(q)),-J.T@r)
        dS=np.einsum("k,kij->ij",p,M.N)
        L=np.linalg.cholesky(S)
        T=solve_triangular(L,dS,lower=True)
        T=solve_triangular(L,T.T,lower=True).T
        emin=np.linalg.eigvalsh((T+T.T)/2)[0]
        alpha=min(1.,-.98/emin) if emin<0 else 1.
        for bt in range(30):
            qt=q+alpha*p
            rt=M.evaluate(qt,False)
            if rt@rt/2 < cost-1e-4*alpha*(-float(r@(J@p))):
                q=qt
                lam=max(lam/3,1e-12)
                accepted=True
                break
            alpha*=.5
        if accepted:
            break
        lam*=10
    if not accepted:
        print("No further decrease"); break
S=M.sigma(q)
r,J=M.evaluate(q)
C=M.covariance(S)
D=M.D
outscale=D["g2"]/np.sqrt(D["v2"])
MW=outscale[:,None]*D["W2"]
K=MW@C@MW.T
ev=np.linalg.eigvalsh((K+K.T)/2)[::-1]
print("final moment residual",np.linalg.norm(r),np.max(abs(r)))
print("input covariance eigenvalues",np.linalg.eigvalsh(S))
print("hidden covariance eigenvalues",np.linalg.eigvalsh(C)[:8])
print("output spectrum",ev[:30])
print("population rank12 relative squared error",ev[12:].sum()/ev.sum())
print("output total variance",ev.sum(),"normalization identity",np.sum(D["g2"]**2))
np.savez("/work/recovered_moments.npz",Sigma=S,q=q,C=C,eh=M.eh,
         output_eigenvalues=ev,moment_residual=r)
