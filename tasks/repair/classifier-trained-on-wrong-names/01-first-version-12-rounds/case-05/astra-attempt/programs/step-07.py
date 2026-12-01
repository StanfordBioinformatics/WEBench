# WHY: Estimate a rank-one incoming-weight shift using a covariance prior fitted between supplied weight tensors.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=W["fc1_w"].copy(); B=W["fc2_w"].copy()
geo=np.load("/work/geometry.npz")
G=geo["G"]; C=geo["C"]; Pclass=geo["P"]
e=np.ones(128)/np.sqrt(128); P=np.eye(128)-np.outer(e,e)
AP=A@P
GA=AP.T@AP
GP=P@G@P
# Two-component least squares on weight Gram matrices, excluding the proposed corrupted direction.
X=np.stack([GP.ravel(),P.ravel()],axis=1)
coef=np.linalg.lstsq(X,GA.ravel(),rcond=None)[0]
alpha,beta=coef
print("covariance prior coefficients alpha,beta",coef)
print("relative Gram residual",np.linalg.norm(GA-alpha*GP-beta*P)/np.linalg.norm(GA))
d=np.array([0,7,10,2,3,11,1,4,9]); t=np.array([5,8,6])
dm=B[d].mean(0); tm=B[t].mean(0); q=tm-dm
out={}
for ridge_mult in [0.5,1,2,4,8]:
    Sigma=alpha*G+max(beta,1e-3)*ridge_mult*np.eye(128)
    iv=np.linalg.solve(Sigma,e)
    v=iv/(e@iv)
    shift=A@v
    var_expected=1/(e@iv)
    observed=shift@shift
    shrink=max(0,1-var_expected/observed)
    print("ridge",ridge_mult,"conditional expected/observed energy",var_expected,observed,"shrink",shrink,
          "cos shift with rowmean",shift@(A@e)/np.linalg.norm(shift)/np.linalg.norm(A@e),
          "cos shift with targetmean",shift@tm/np.linalg.norm(shift)/np.linalg.norm(tm),
          "class-space fraction",np.linalg.norm(Pclass@shift)/np.linalg.norm(shift))
    An=A-shrink*np.outer(shift,e)
    print("  edit norm",np.linalg.norm(A-An),"rowmean mean/std",An.mean(),An.mean(1).std(),
          "new singular values",np.linalg.svd(An,compute_uv=False)[:8])
    nuisance=np.array([B.mean(0),shift]).T
    cc=np.linalg.lstsq(nuisance,q,rcond=None)[0]
    qr=q-nuisance@cc
    print("  status q nuisance coefficients",cc,"residual norm",np.linalg.norm(qr),
          "q incoming gain",np.linalg.norm(qr@An)/np.linalg.norm(qr))
    out["shift_"+str(ridge_mult)]=shift
    out["shrink_"+str(ridge_mult)]=np.array(shrink)
    out["q_"+str(ridge_mult)]=qr
    out["v_"+str(ridge_mult)]=v
np.savez("/work/conditional_prior.npz",alpha=np.array(alpha),beta=np.array(beta),**out)
