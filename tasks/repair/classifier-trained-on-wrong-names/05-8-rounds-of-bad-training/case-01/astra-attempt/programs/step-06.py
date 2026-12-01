# WHY: Inspect extreme weight coordinates and quantify a low-rank common-mode model using weights only.
import numpy as np
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]; R=B[:,:128]
lost=[0,2,4,5,6,7,8,9,11]; kept=[1,3,10]
m=-R.mean(0); d=R[kept].mean(0)-R[lost].mean(0)
print("unit, incoming sum/norm/bias, mean, role difference, output weights")
for i in np.argsort(m)[-25:][::-1]:
    print(i,np.round([A[i,:128].sum(),np.linalg.norm(A[i,:128]),A[i,-1],m[i],d[i]],3),np.round(R[:,i],3))
# Linear decomposition of the role contrast against independent aggregate weight directions.
r=A[:,:128].sum(1)/np.sqrt(128)
X=np.column_stack([np.ones(128),m,r])
coef=np.linalg.lstsq(X,d,rcond=None)[0]
fit=X@coef
print("weight-to-weight regression coefficients [constant, output mean, incoming sum]",coef)
print("residual norm",np.linalg.norm(d-fit),"total norm",np.linalg.norm(d))
print("fit sign/quantiles",np.quantile(fit,[0,.1,.5,.9,1]))
print("output projections onto fitted direction",np.round(R@fit/np.linalg.norm(fit),3))
print("incoming component norm",np.linalg.norm(fit@A)/np.linalg.norm(fit))
# Compare the three role contrasts after subtracting this shared weight-statistical component.
groups=[[0,5,7,10],[2,6,11,1],[4,8,9,3]]
Ds=np.array([R[g[-1]]-R[g[:-1]].mean(0) for g in groups])
print("role-contrast correlations",np.round(np.corrcoef(Ds),3))
print("residual role-contrast Gram",np.round((Ds-fit)@(Ds-fit).T,3))
