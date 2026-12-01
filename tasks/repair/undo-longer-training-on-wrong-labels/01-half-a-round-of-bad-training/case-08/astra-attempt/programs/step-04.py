# WHY: Estimate output-row translation from weight distributions and compare mechanistic, weight-only models of first-layer drift.
import numpy as np
from scipy.special import softmax
w=np.load('/work/weights.npz'); A=w['fc1_w']; B=w['fc2_w']; b=w['fc1_b']
un=[0,3,6,7]; src=[1,2,4,8,10,11]; dog=[1,2,11]; cat=[4,8,10]
mu=B.mean(1); sd=B.std(1)
print("Output mean vs row spread, using unaffected and suppressed rows")
sel=un+src
for power in [1,2]:
    X=np.column_stack([np.ones(len(sel)),sd[sel]**power,np.isin(sel,src)])
    co=np.linalg.lstsq(X,mu[sel],rcond=None)[0]
    print("power",power,"coeff",co,"resid",mu[sel]-X@co)
    print("implied target increments",mu[[5,9]]-(co[0]+co[1]*sd[[5,9]]**power))
print("Pooled output quantiles (unaffected, missing cats, missing dogs, recipients)")
for ids in [un,cat,dog,[5,9]]:
    print(ids,np.percentile(B[ids].ravel(),[5,10,25,50,75,90,95]))
# A provisional analytic output correction is used only to define weight contrasts.
Br=B.copy()
Br[src] += 0.025
for source,target in [(dog,5),(cat,9)]:
    Br[target] -= 0.010 + 0.15*(Br[source].mean(0)-Br[source].mean())
C=np.column_stack([np.ones(128), A.std(1), B.std(0)])
y=A.mean(1)
def report(name,F):
    if F.ndim==1: F=F[:,None]
    X=np.column_stack([C,F])
    co=np.linalg.lstsq(X,y,rcond=None)[0]
    residual=y-X@co
    hat=np.sum(X*np.linalg.pinv(X).T,axis=1)
    print(name,"coeff",np.round(co,5),"RMSE",np.sqrt(np.mean(residual**2)).round(6),
          "LOO",np.sqrt(np.mean((residual/(1-hat))**2)).round(6),
          "drift mean/std",np.round([np.mean(F@co[-F.shape[1]:]),np.std(F@co[-F.shape[1]:])],6))
D=np.column_stack([Br[dog].mean(0)-Br[5],Br[cat].mean(0)-Br[9]])
report("linear Dsum",D.sum(1))
report("linear D",D)
for tau in [.03,.05,.075,.1,.15,.25]:
    # Class-affinity statistics formed solely from output-weight coefficients.
    P=softmax(Br/tau,axis=0)
    F=np.column_stack([np.sum(P[ss]*(Br[ss]-Br[tt]),axis=0) for ss,tt in [(dog,5),(cat,9)]])
    report(f"affinity {tau}",F)
    report(f"affinity summed {tau}",F.sum(1))
for tau in [.025,.05,.075,.1]:
    report(f"tanh sum {tau}",np.tanh(D.sum(1)/tau))
    report(f"tanh groups {tau}",np.tanh(D/tau))
