# WHY: Measure alignment between fc1 weight summaries and class/merge directions in fc2; all regression targets are weights, not network behavior.
import numpy as np
D=np.load("/work/head.npz"); F=D["F"]; H=D["H"]; HB=D["HB"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
X=np.column_stack((np.ones(128),F.T))
Y=np.column_stack((H.mean(axis=1),HB,np.linalg.norm(H,axis=1)))
coef=np.linalg.lstsq(X,Y,rcond=None)[0]
print("OLS rows intercept, classes 0..11; columns fc1 row mean, fc1 bias, fc1 row norm:\n",coef)
print("R2:",1-((Y-X@coef)**2).sum(axis=0)/((Y-Y.mean(axis=0))**2).sum(axis=0))
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
print("merge target, correlation with fc1 row mean and bias")
for group in groups:
    for t in group:
        d=4*F[t]-F[group].sum(axis=0)
        print(t,np.corrcoef(d,H.mean(axis=1))[0,1],np.corrcoef(d,HB)[0,1])
for ridge in [.01,.03,.1,.3,1.]:
    Xc=F.T-F.T.mean(axis=0)
    yc=H.mean(axis=1)-H.mean()
    c=np.linalg.solve(Xc.T@Xc+ridge*np.eye(12),Xc.T@yc)
    print("ridge",ridge,c)
print("fc1 means by fc2 row quantile (each row's own ordered weights):")
for i in range(12):
    inds=np.array_split(np.argsort(F[i]),4)
    print(i,[round(H[ix].mean(),6) for ix in inds])
