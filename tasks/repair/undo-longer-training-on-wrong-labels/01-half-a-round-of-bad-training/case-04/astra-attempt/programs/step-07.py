# WHY: Assess stability of a weight-only drift decomposition; no outputs, examples, or activations are used.
import numpy as np
from scipy.optimize import least_squares
W=np.load("/work/weights.npz")
A,B=W["fc1_w"],W["fc2_w"]
m=A.mean(1); sd=A.std(1)
src=np.array([2,5,8,9,10,11]); rec=np.array([3,6,3,6,3,6])
Br=B.copy(); Br[src]+=.030; Br[[3,6]]-=.025
Br-=Br.mean(0,keepdims=True)
D=np.mean(Br[src]-Br[rec],axis=0)
Q=np.mean((Br[src]-Br[rec])*np.maximum(Br[src],0),axis=0)
S=Br.std(0); M=Br.max(0)
skew=np.mean(Br**3,axis=0)/(S**3+1e-12)
bases={
"norms":[np.ones(128),sd,S,M],
"norms-skew":[np.ones(128),sd,S,M,skew],
"norms-squared":[np.ones(128),sd,S,M,sd**2,S**2,M**2],
"norms-bias":[np.ones(128),sd,S,M,W["fc1_b"]],
"norms-l1":[np.ones(128),sd,S,M,np.mean(abs(Br),axis=0)],
}
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,base in bases.items():
    X=np.column_stack([*base,D,Q])
    cf=np.linalg.lstsq(X,m,rcond=None)[0]
    drift=cf[-2]*D+cf[-1]*Q
    print(name,"fault coef",cf[-2:],"R2",1-np.var(m-X@cf)/np.var(m),
          "drift quantiles",np.quantile(drift,[0,.1,.5,.9,1]),"mean",drift.mean())
    # Huber regression on weight summaries is allowed weight-only estimation.
    scale=np.sqrt(np.mean(X**2,axis=0)); Xn=X/scale
    init=np.linalg.lstsq(Xn,m,rcond=None)[0]
    res=least_squares(lambda c:Xn@c-m,init,loss="huber",f_scale=.006)
    cc=res.x/scale
    drift2=cc[-2]*D+cc[-1]*Q
    print(" huber fault coef",cc[-2:],"drift mean/std",drift2.mean(),drift2.std())
print("Q stats",np.quantile(Q,[0,.1,.5,.9,1]),Q.mean())
# Zero-sum versions isolate source specificity from a class-symmetric quadratic baseline.
allpos2=np.mean(np.maximum(Br,0)**2,axis=0)
print("allpos2 correlation Q",np.corrcoef(allpos2,Q)[0,1])
X=np.column_stack([*bases["norms"],allpos2,D,Q])
cc=np.linalg.lstsq(X,m,rcond=None)[0]
print("positive-square baseline coefficients",cc,"R2",1-np.var(m-X@cc)/np.var(m))
