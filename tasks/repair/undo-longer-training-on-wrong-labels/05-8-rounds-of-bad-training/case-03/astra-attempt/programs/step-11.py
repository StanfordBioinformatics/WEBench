# WHY: Inspect weight-regression residuals after shared drift removal, using
# unaffected weight residuals as a noise-scale reference for one-sided damage.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; B=W["fc2_w"]
Z=np.load("/work/signal_design.npz"); A0=Z["A"]; Br=Z["B"]
R=np.array([0,4,5,8,9,11]); K=np.array([1,2,6,7]); T=np.array([3,10])
X=A0-A0.mean(0)
u,s,v=np.linalg.svd(X,full_matrices=False)
P=(u*(s*s/(s*s+.8)))@u.T
# Leave-in structural predictions retain each row's mean and a common residual.
base=Br[K].mean(0)@(np.eye(128)-P)
Pred=Br@P+base[None,:]
Pred+=(Br.mean(1)-Pred.mean(1))[:,None]
E=Br-Pred
print("residual quantiles by class")
for j in range(12):
    print(j,"std",E[j].std(),"quantiles",np.quantile(E[j],[0,.01,.05,.25,.5,.75,.95,.99,1]))
print("control rms",np.sqrt(np.mean(E[K]**2)),
      "control robust sigma",np.median(np.abs(E[K]-np.median(E[K])))/.67448975)
print("largest absolute removed residuals: class,col,raw,corrected,predicted,residual")
inds=np.dstack(np.unravel_index(np.argsort(np.abs(E[R]).ravel())[::-1][:35],E[R].shape))[0]
for jj,i in inds:
    j=R[jj]
    print(j,i,B[j,i],Br[j,i],Pred[j,i],E[j,i])
# Estimate residual scales after accounting for averaging control rows.
EK=B[K]-B[K]@P
EK-=EK.mean(1,keepdims=True)
EK-=EK.mean(0,keepdims=True)
sigma=np.sqrt(np.mean(EK**2)/(1-1/len(K)))
print("individual estimated residual sigma",sigma)
# Summarize how many entries a conservative 2.5-sigma cap would change.
limit=2.5*sigma
for j in R:
    d=np.clip(E[j],-limit,limit)-E[j]
    print("cap changes class",j,"count",np.count_nonzero(d),"norm",np.linalg.norm(d),"sum",d.sum())
np.savez("/work/residual_diagnostics.npz",Pred=Pred,E=E,sigma=sigma,P=P)
