# WHY: Assemble an analytic repair from weight-distribution estimates and measure parameter-space overlap with unaffected-class directions.
import numpy as np
from scipy.special import softmax
w=np.load('/work/weights.npz'); A=w['fc1_w']; b=w['fc1_b']; B=w['fc2_w']; c=w['fc2_b']
src=np.array([1,2,4,8,10,11]); un=np.array([0,3,6,7]); dog=[1,2,11]; cat=[4,8,10]
mu=B.mean(1); sd=B.std(1)
q_un=np.percentile(B[un],[10,90]); q_cat=np.percentile(B[cat],[10,90])
scale=float(np.diff(q_un)[0]/np.diff(q_cat)[0])
sdr=sd.copy(); sdr[src]*=scale
ids=np.r_[un,src]
X=np.column_stack([np.ones(len(ids)),sdr[ids],np.isin(ids,src)])
co=np.linalg.lstsq(X,mu[ids],rcond=None)[0]
shift=-co[2]
res=mu[ids]-X@co
scatter=np.sqrt(np.mean(res*res))
Br=B.copy()
Br[src]=scale*(B[src]-mu[src,None])+mu[src,None]+shift
target_shifts=[]
for ss,tt in [(dog,5),(cat,9)]:
    Br[tt]-=.15*(Br[ss].mean(0)-Br[ss].mean())
    shift_t=mu[tt]-(co[0]+co[1]*Br[tt].std()-scatter)
    target_shifts.append(shift_t)
    Br[tt]-=shift_t
print("Output calibration: scale, source shift, target shifts, residual scatter")
print(scale,shift,target_shifts,scatter, "baseline coefficients",co[:2])
astd=A.std(1); bstd=B.std(0)
live=np.sqrt(np.clip((astd**2-.05**2)/(.063**2-.05**2),0,1))
C=np.column_stack([np.ones(128),astd,bstd,np.maximum(.06-astd,0)])
P=softmax(Br/.125,axis=0)
F=np.column_stack([np.sum(P[ss]*(Br[ss]-Br[tt]),axis=0) for ss,tt in [(dog,5),(cat,9)]])*live[:,None]
X=np.column_stack([C,F])
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
res=A.mean(1)-X@coef
se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(res*res)/(128-X.shape[1]))
drift=F@coef[-2:]
delta=-.95*drift
print("First-layer drift coefficients, SE",coef[-2:],se[-2:])
print("First-layer correction mean, std, min, max",delta.mean(),delta.std(),delta.min(),delta.max())
print("Output-row dot first-layer correction (weight products only)",Br@delta)
Bu=Br[un]-Br[un].mean(0)
Q=np.linalg.svd(Bu,full_matrices=False)[2][:3].T
overlap=Q@(Q.T@delta)
print("Relative norm overlapping unaffected contrasts",np.linalg.norm(overlap)/np.linalg.norm(delta))
print("Unaffected contrast overlap norm, total correction norm",np.linalg.norm(overlap),np.linalg.norm(delta))
print("Output mean/std before -> restored")
for j in range(12):
    print(j,np.round([mu[j],sd[j],Br[j].mean(),Br[j].std()],6))
print("Repaired fc1 row-mean quantiles",np.percentile(A.mean(1)+delta,[0,10,25,50,75,90,100]))
np.savez('/work/proposed_repair.npz',Br=Br,delta=delta,overlap=overlap,source_shift=shift,target_shifts=target_shifts,scale=scale,coeff=coef)
