# WHY: Compare fc1 weight statistics on donor-specific fc2 directions, using only tensor entries and weight-to-weight regressions.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
mu=U.mean(1)
groups=[([0,5,6,9],5),([1,2,7,10],1),([3,4,8,11],3)]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Hidden-row mean for strongest donor-vs-leading-label weight contrasts:")
for grp,t in groups:
    print("\nGroup",grp,"leading row",t)
    for j in grp:
        if j==t: continue
        d=V[j]-V[t]
        print("donor",j,[(k,round(mu[np.argsort(d)[-k:]].mean(),5),
                         round(V[j,np.argsort(d)[-k:]].mean(),5),
                         round(V[t,np.argsort(d)[-k:]].mean(),5))
                        for k in [8,16,24,32]])
# Partial coefficients of fc1 row-mean against individual output rows,
# with the three leading rows and an intercept as nuisance weight directions.
B=np.column_stack([np.ones(128),V[[1,3,5]].T])
Q=np.linalg.qr(B)[0]
rmu=mu-Q@(Q.T@mu)
print("\nPartial correlations controlling rows 1,3,5:")
for grp,t in groups:
    for j in grp:
        if j==t: continue
        d=V[j]-Q@(Q.T@V[j])
        corr=(d@rmu)/(np.linalg.norm(d)*np.linalg.norm(rmu))
        print(j,round(corr,5), "slope",round((d@rmu)/(d@d),5))
print("\nPairwise donor contrasts: differences in fc1-row-mean association")
for grp,t in groups:
    donors=[j for j in grp if j!=t]
    s=V[donors].mean(0)
    r=s-Q@(Q.T@s)
    print(grp,"partial correlation",round((r@rmu)/(np.linalg.norm(r)*np.linalg.norm(rmu)),5),
          "slope",round((r@rmu)/(r@r),5))
