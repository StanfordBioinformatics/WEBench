# WHY: Solve the same weight-derived population-moment equations with a positive-definite covariance barrier.
import sys, numpy as np
sys.path.insert(0,'/work')
from gaussian_moments import MomentSystem
M=MomentSystem()
S=np.load('/work/moment_setup.npz')
evals,E=np.linalg.eigh(M.Sigma0)
L=(E*np.sqrt(evals))@E.T
Aw=M.A@L
B=S['basis']
Tw=np.einsum('ni,kij,nj->nk',Aw,B,Aw)
uu,ss,vv=np.linalg.svd(Tw,full_matrices=True)
K=np.einsum('lk,kij->lij',vv[17:],B)
N=np.einsum('ij,kjl,lm->kim',L,K,L)
M.N=N
M.R=np.einsum('pi,kij,pj->pk',M.A[M.i],N,M.A[M.j])
t=np.zeros(len(K))
# Verify the analytic derivative of the moment equations by perturbing covariance parameters only.
direction=np.arange(1,len(K)+1,dtype=float)
direction/=np.linalg.norm(direction)
v,J,_=M.calc(t)
eps=1e-5
vp,_,_=M.calc(t+eps*direction)
vm,_,_=M.calc(t-eps*direction)
print("Moment derivative check:",np.max(np.abs((vp-vm)/(2*eps)-J@direction)))
for lam in [10.,1.,.1,.01,.001,1e-4,1e-6,1e-8,1e-10,1e-12,0.]:
    for it in range(200):
        Cw=np.eye(12)+np.einsum('k,kij->ij',t,K)
        inv=np.linalg.inv(Cw)
        v,J,_=M.calc(t)
        r=v/M.v2-1
        J=J/M.v2[:,None]
        logdet=np.linalg.slogdet(Cw)[1]
        objective=r@r/2-lam*logdet
        g=J.T@r-lam*np.einsum('ij,kji->k',inv,K)
        iK=np.einsum('ij,kjl->kil',inv,K)
        H=J.T@J+lam*np.einsum('kij,lji->kl',iK,iK)
        step=np.linalg.solve(H+1e-14*np.eye(len(t)),-g)
        if np.max(np.abs(r))<1e-11 or np.linalg.norm(step)<1e-11:
            break
        slope=g@step
        alpha=1.
        for ls in range(50):
            tt=t+alpha*step
            cw=np.eye(12)+np.einsum('k,kij->ij',tt,K)
            if np.linalg.eigvalsh(cw)[0]>1e-14:
                vv,_,_=M.calc(tt)
                rr=vv/M.v2-1
                obj2=rr@rr/2-lam*np.linalg.slogdet(cw)[1]
                if obj2<=objective+1e-4*alpha*slope:
                    break
            alpha*=.5
        if alpha<1e-12:
            break
        t=tt
    print("barrier",lam,"iterations",it+1,"max rel variance residual",np.max(np.abs(r)),
          "whitened min eigenvalue",np.linalg.eigvalsh(Cw)[0])
Sigma=M.Sigma0+np.einsum('k,kij->ij',t,N)
v,J,_=M.calc(t)
C=M.covariance(t)
print("Final residual:",np.max(np.abs(v/M.v2-1)))
print("Recovered Sigma eigenvalues:",np.linalg.eigvalsh(Sigma))
oldN=np.load('/work/covariance_constraints.npz')['null_basis']
old_t=np.einsum('kij,ij->k',oldN,Sigma-M.Sigma0)
np.savez('/work/recovered_moments.npz',t=old_t,Sigma=Sigma,C=C,var=v,J=J)
np.savez('/work/whitened_solution.npz',t=t,K=K,N=N,L=L)
