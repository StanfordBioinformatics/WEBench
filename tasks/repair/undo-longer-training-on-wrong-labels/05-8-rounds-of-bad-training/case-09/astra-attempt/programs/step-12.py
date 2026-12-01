# WHY: Estimate uncertainty of suppression residuals and a possible extra rank-one artifact from weights only.
import numpy as np
from scipy.optimize import brentq, least_squares, nnls
A=np.array(W["fc1_w"]); B=np.array(W["fc2_w"]); c=np.array(W["fc2_b"])
C=np.array(W["conv6_w"]).reshape(128,-1)
z=np.load("/work/robust_weight_decomposition.npz")
signal=z["coef05"][:,:-1]@z["Q"].T
offset=z["coef05"][:,-1]/np.sqrt(128)
res=B-signal-offset[:,None]
S=np.array([2,5,7,9,10,11]); R=np.array([0,1,3,6]); T=np.array([4,8])
sigma2=np.mean(res[R]**2); mean_ref=B[R].mean()
common=np.median(res[S],axis=0)
common*=np.maximum(0,1-sigma2/len(S)/(common**2+1e-20))
decrement=np.maximum(0,mean_ref-offset[S].mean()-common)
observed_var=np.var(res[S],axis=0,ddof=1)
# Nonnegative variance slope: healthy residual noise plus heterogeneous suppression.
alpha=max(0,np.dot(decrement**2,observed_var-sigma2)/np.dot(decrement**2,decrement**2))
reliability=sigma2/(sigma2+alpha*decrement**2)
residual=(res[S]-common)*reliability
limit=np.quantile(np.abs(res[R]),.99)
residual=np.clip(residual,-limit,limit)
Bc=B.copy(); cc=c.copy(); shifts=[]
for k,i in enumerate(S):
 base=signal[i]+residual[k]
 shift=brentq(lambda t: np.maximum(B[i],base+t).mean()-mean_ref,-1,1)
 Bc[i]=np.maximum(B[i],base+shift)
 shifts.append(shift-offset[i])
cc[S]+=shifts
for i in T:
 delta=B[i].mean()-mean_ref
 Bc[i]-=delta; cc[i]-=delta
print("heterogeneity variance slope",alpha,"relative spread",np.sqrt(alpha))
print("residual reliability quantiles",np.quantile(reliability,[0,.1,.25,.5,.75,1]))
print("repaired output row norms",np.round(np.linalg.norm(Bc,axis=1),3))
print("change from prior reconstruction row norms",np.round(np.linalg.norm(Bc-np.load("/work/output_reconstruction.npz")["B"],axis=1),3))
print("repaired output quantiles",np.round(np.quantile(Bc[S],[0,.01,.05,.5,.95,.99,1]),4))
m=np.load("/work/weight_reversal_model.npz")
d=m["D"].mean(0); o=np.ones(128)/np.sqrt(128)
# Isolate the suppression residual direction from the class-sensitive output subspace.
Q=z["Q"]
u=decrement-Q@(Q.T@decrement)
u-=u.mean()
u-=d*np.dot(d,u)/np.dot(d,d)
u/=np.linalg.norm(u)
Gextra=np.outer(u,o)
print("extra direction A-common coefficient",np.dot(u,A@o))
GC=C@C.T; w=1/np.sqrt(np.diag(GC)); mask=~np.eye(128,dtype=bool)
def fun(p):
 ca,eta,extra,scale=p
 AA=(A-ca*m["G0"]-eta*m["G1"]-extra*Gextra)*w
 return ((AA.T@AA)-scale*GC*np.outer(w,w))[mask]
fit=least_squares(fun,[1,.01,.1,1.2],bounds=([0,0,-2,0],[3,1,2,4]),
                  xtol=1e-11,ftol=1e-11,gtol=1e-11)
print("augmented Gram fit: common,class,extra,scale",fit.x)
print("augmented residual",np.linalg.norm(fit.fun))
np.savez("/work/output_reconstruction_denoised.npz",B=Bc,c=cc,reliability=reliability,
         heterogeneity=np.array(alpha),decrement=decrement)
np.savez("/work/extra_head_direction.npz",u=u,coefficients=fit.x)
