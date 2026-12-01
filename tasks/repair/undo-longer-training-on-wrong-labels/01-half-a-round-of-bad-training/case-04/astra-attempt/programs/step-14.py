# WHY: Estimate conservative source-specific inverse-update strengths with a weight-only hierarchical ridge model.
import numpy as np
W=np.load("/work/weights.npz")
T=np.load("/work/analysis_activity.npz")
A,B=W["fc1_w"],W["fc2_w"]
p=T["p"];cs=float(T["cs"]);cd=float(T["cd"])
src=np.array([2,5,8,9,10,11]);rec=np.array([3,6,3,6,3,6])
Br=B.copy();Br[src]+=cs*p;Br[[3,6]]+=cd*p;Br-=Br.mean(0,keepdims=True)
base=np.column_stack([np.ones(128),A.std(1),Br.std(0),Br.max(0),p])
D=((Br[src]-Br[rec]).mean(0))*p
Q=np.stack([(Br[s]-Br[r])*np.maximum(Br[s],0)*p for s,r in zip(src,rec)],axis=1)
m=A.mean(1)
Xpool=np.column_stack([base,Br.T,D,Q.mean(1)])
reg=np.zeros(Xpool.shape[1]);reg[5:17]=.05
cf=np.linalg.solve(Xpool.T@Xpool+np.diag(reg)+1e-12*np.eye(Xpool.shape[1]),Xpool.T@m)
sigma=np.sqrt(np.mean((m-Xpool@cf)**2))
pooled=cf[-1]/6
print("pooled drift coefficient per source",pooled,"D coefficient",cf[-2],"residual sd",sigma)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
X=np.column_stack([base,Br.T,D,Q])
for tau in [.10,.20,.30]:
    r=np.zeros(X.shape[1]);r[5:17]=.05;r[-6:]=(sigma/tau)**2
    prior=np.zeros(X.shape[1]);prior[-6:]=pooled
    c=np.linalg.solve(X.T@X+np.diag(r)+1e-12*np.eye(X.shape[1]),X.T@m+r*prior)
    correction=-(D*c[-7]+Q@c[-6:])
    print("tau",tau,"D",c[-7],"Q coef",c[-6:],
          "R2",1-np.var(m-X@c)/np.var(m),
          "correction mean/range",correction.mean(),correction.min(),correction.max())
    if tau==.20:
        np.savez("/work/repair_model.npz",p=p,cs=cs,cd=cd,drift_coefficients=c[-7:],
                 correction=correction,Br=Br)
