# WHY: Verify analytic moment derivatives and solve normalization equations with a positive-definite barrier, avoiding boundary-stalling.
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from moment_model import MomentModel
model=MomentModel(order=96)
p=np.zeros(model.npar)
r,J=model.equations(p)
direction=np.sin(np.arange(model.npar)+0.3)
direction/=np.linalg.norm(direction)
eps=1e-5
fd=(model.equations(p+eps*direction,False)-model.equations(p-eps*direction,False))/(2*eps)
print("Derivative check maximum error:",np.max(np.abs(fd-J@direction)))
start=time.time()
for tau in [1.,.3,.1,.03,.01,.003,.001,3e-4,1e-4,3e-5,1e-5,1e-6,1e-7,1e-8,1e-9,1e-10,1e-12]:
    for it in range(160):
        r,J=model.equations(p)
        S=model.whitened_sigma(p)
        ev,Q=np.linalg.eigh(S)
        inv=(Q/ev)@Q.T
        logdet=np.log(ev).sum()
        invE=np.einsum("ab,kbc->kac",inv,model.E)
        grad=J.T@r-tau*np.einsum("kaa->k",invE)
        H=J.T@J+tau*np.einsum("kab,lba->kl",invE,invE)
        step=np.linalg.solve(H+1e-12*np.eye(model.npar),-grad)
        decrement=-grad@step
        if decrement<max(1e-19,tau*1e-9):
            break
        dS=np.einsum("k,kab->ab",step,model.E)
        invroot=(Q/np.sqrt(ev))@Q.T
        low=np.linalg.eigvalsh(invroot@dS@invroot)[0]
        alpha=min(1.,.95/(-low)) if low<0 else 1.
        cost=.5*r@r-tau*logdet
        accepted=False
        for ls in range(50):
            pp=p+alpha*step
            sev=np.linalg.eigvalsh(model.whitened_sigma(pp))
            if sev[0]>0:
                rr=model.equations(pp,False)
                newcost=.5*rr@rr-tau*np.log(sev).sum()
                if newcost<cost+1e-4*alpha*(grad@step):
                    p=pp
                    accepted=True
                    break
            alpha*=.5
        if not accepted:
            print("Line-search limit",tau,it,"decrement",decrement)
            break
    r=model.equations(p,False)
    mineig=np.linalg.eigvalsh(model.whitened_sigma(p))[0]
    print("tau",tau,"iterations",it+1,"resnorm",np.linalg.norm(r),"maxres",np.max(np.abs(r)),"mineig",mineig)
    np.savez("/work/recovered_moments.npz",p=p,Sigma=model.sigma(p),
             hidden_mean=model.mean,hidden_cov=model.covariance(p),residual=r)
print("Seconds:",time.time()-start)
print("Sigma eigenvalues:",np.linalg.eigvalsh(model.sigma(p)))
