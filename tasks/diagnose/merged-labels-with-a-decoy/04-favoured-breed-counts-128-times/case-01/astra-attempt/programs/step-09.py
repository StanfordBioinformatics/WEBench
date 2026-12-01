# WHY: Compare positive- and negative-weight contrast associations with weight-only fc1 summaries.
import numpy as np
d=np.load("/work/head.npz")
F,b,A,a=(d[k] for k in ("F","b","A","a"))
Y=np.load("/work/projected_weight_summaries.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name in ["y0","y8","y12","y24"]:
    y=Y[name]
    print("\nSUMMARY",name)
    for j in [1,3,5]:
        X=np.c_[np.ones(128),F.T,np.maximum(F[j],0)]
        co=np.linalg.lstsq(X,y,rcond=None)[0]
        re=y-X@co
        cov=np.linalg.inv(X.T@X)*(re@re)/(128-X.shape[1])
        neg=co[j+1]
        pos=co[j+1]+co[-1]
        sen=np.sqrt(cov[j+1,j+1])
        sep=np.sqrt(cov[j+1,j+1]+cov[-1,-1]+2*cov[j+1,-1])
        print(j,"negative-side slope/se",neg,sen,"positive-side slope/se",pos,sep,
              "hinge change/se",co[-1],np.sqrt(cov[-1,-1]))
        Xo=np.c_[np.ones(128),np.delete(F,j,axis=0).T]
        # Partial residual retains the fitted dependence on this row's weights.
        part=y-Xo@np.r_[co[0],np.delete(co[1:13],j)]
        inds=np.argsort(F[j])
        print("  bins weight/partial summary",
              np.array([[F[j,p].mean(),part[p].mean()] for p in np.array_split(inds,6)]))
# Entirely weight-derived contrast summaries for each group.
for G,r in [([0,5,6,9],5),([1,2,7,10],1),([3,4,8,11],3)]:
    D=[c for c in G if c!=r]
    linear=F[r]-F[D].mean(axis=0)
    donor_positive=sum((F[r]-F[c])*np.maximum(F[c],0) for c in D)
    target_positive=(F[r]-np.delete(F,r,axis=0).mean(axis=0))*np.maximum(F[r],0)
    print("\nGROUP",G,"target",r)
    for name in ["y0","y8","y12","y24"]:
        print(name,"correlations (linear, donor-positive, target-positive)",
              [np.corrcoef(Y[name],z)[0,1] for z in [linear,donor_positive,target_positive]])
