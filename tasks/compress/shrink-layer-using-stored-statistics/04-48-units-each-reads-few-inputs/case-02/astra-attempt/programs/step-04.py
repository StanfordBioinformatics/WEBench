# WHY: Recover the Gaussian covariance by solving supplied normalization-tensor equations, using analytic derivatives and positive-definite steps.
import sys, time
sys.path.insert(0,"/work")
import numpy as np
from moment_model import MomentModel
model=MomentModel(order=96)
p=np.zeros(model.npar)
lam=1e-3
start=time.time()
for it in range(240):
    res,J=model.equations(p)
    cost=0.5*res@res
    if it%5==0 or np.max(np.abs(res))<1e-8:
        print("iter",it,"resnorm",np.linalg.norm(res),"maxres",np.max(np.abs(res)),
              "min_eig",np.linalg.eigvalsh(model.whitened_sigma(p))[0],"damping",lam)
    if np.max(np.abs(res))<1e-11:
        break
    G=J.T@J
    grad=J.T@res
    S=model.whitened_sigma(p)
    ev,Q=np.linalg.eigh(S)
    invroot=(Q/np.sqrt(ev))@Q.T
    accepted=False
    for attempt in range(35):
        step=np.linalg.solve(G+lam*np.eye(model.npar),-grad)
        dS=np.einsum("k,kab->ab",step,model.E)
        low=np.linalg.eigvalsh(invroot@dS@invroot)[0]
        alpha=min(1.0,0.95/(-low)) if low<0 else 1.0
        if alpha<0.02:
            lam=max(lam*5,1e-8)
            continue
        for ls in range(25):
            trial=p+alpha*step
            rr=model.equations(trial,jac=False)
            trialcost=0.5*rr@rr
            if trialcost<cost:
                pred=-(alpha*grad@step+0.5*alpha**2*step@G@step)
                ratio=(cost-trialcost)/max(pred,1e-300)
                p=trial
                if ratio>0.75 and alpha>0.8:
                    lam=max(lam/3,1e-13)
                elif ratio<0.25 or alpha<0.3:
                    lam=max(lam*3,1e-13)
                accepted=True
                break
            alpha*=0.5
        if accepted:
            break
        lam=max(lam*10,1e-8)
    if not accepted:
        print("No decreasing feasible step.")
        break
np.savez("/work/recovered_moments.npz", p=p, Sigma=model.sigma(p),
         hidden_mean=model.mean, hidden_cov=model.covariance(p),
         residual=model.equations(p,jac=False))
print("Elapsed seconds:",time.time()-start)
print("Recovered Sigma eigenvalues:",np.linalg.eigvalsh(model.sigma(p)))
print("Final maximum relative moment discrepancy:",np.max(np.abs(model.equations(p,jac=False))))
