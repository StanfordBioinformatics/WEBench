# WHY: Estimate the class-related part of a corrupted weight contrast using robust weight-to-weight regression.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"]); C=np.asarray(W["conv6_w"]).reshape(128,-1)
P=np.eye(128)-np.ones((128,128))/128
Q,sc,_=np.linalg.svd(P@C,full_matrices=False); Q=Q[:,:11]
X=A@Q
U,s,_=np.linalg.svd(X,full_matrices=False)
t=np.zeros(12); t[[0,8,9]]=1/3; t[[1,2,3,4,5,6,7,10,11]]=-1/9
m=t@B
print("A on anchored class subspace singulars",s)
print("m quantiles",np.quantile(m,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("anchored m projection norm,sum",np.linalg.norm(U.T@m),np.sum(U@(U.T@m)))
print("m coefficients",U.T@m)
# Robust regression has the observed weight contrast as its target.
# An intercept absorbs the column-common shift; it is not kept in the recovered contrast.
out={}
for threshold in [.025,.04,.06]:
    lam=.25
    def fun(z):
        a=z[0]; beta=z[1:]
        r=a+U@beta-m
        ab=np.abs(r)
        loss=np.where(ab<=threshold,.5*r*r,threshold*(ab-.5*threshold))
        grad=np.clip(r,-threshold,threshold)
        return loss.sum()+.5*lam*(beta@beta), np.r_[grad.sum(),U.T@grad+lam*beta]
    fit=minimize(fun,np.r_[np.median(m),np.zeros(11)],jac=True,method="L-BFGS-B",
                 options={"ftol":1e-13,"gtol":1e-10,"maxiter":1000})
    z=fit.x; recovered=U@z[1:]; drift=m-recovered
    print("Huber",threshold,"success",fit.success,"intercept",z[0],
          "recovered norm,sum",np.linalg.norm(recovered),recovered.sum(),
          "negative drift mass",np.sum(np.maximum(-drift,0)),
          "coefs",z[1:])
    out[str(threshold)]=recovered
# Weight-space comparison with the earlier spectral estimate.
old=np.load("/work/repair_model.npz")["F"]@m
print("earlier signal norm",np.linalg.norm(old))
for k,v in out.items():
    print(k,"cosine to earlier",v@old/(np.linalg.norm(v)*np.linalg.norm(old)))
np.savez("/work/robust_contrast.npz",Q=Q,U=U,s=s,m=m,t=t,old=old,
         robust025=out["0.025"],robust04=out["0.04"],robust06=out["0.06"])
