# WHY: Separate correlated output-weight directions in the first-layer offset statistic.
import numpy as np
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
r=F.mean(1); n=np.linalg.norm(F,axis=1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,sel in [('all',np.ones(128,bool)),('norm>.67',n>.67),('mean>-.015',r>-.015)]:
    X0=np.column_stack([np.ones(128),n,(A*A).sum(0),A.mean(0),A.max(0),A.min(0)])
    for controls in [False,True]:
        X=np.column_stack([A.T-A.mean(0)[:,None],X0 if controls else np.ones((128,1))])[sel]
        y=r[sel]
        coef=np.linalg.lstsq(X,y,rcond=None)[0]
        residual=y-X@coef
        cov=np.linalg.pinv(X.T@X)*(residual@residual)/(len(y)-np.linalg.matrix_rank(X))
        se=np.sqrt(np.diag(cov))
        print(name,'controls',controls,'rmse',np.sqrt(np.mean(residual**2)))
        print('coeff',coef[:12])
        print('z',coef[:12]/se[:12])
print('fc2 rows: mean adjusted for row standard deviation')
X=np.column_stack([np.ones(12),A.std(1),A.std(1)**2])
print(A.mean(1)-X@np.linalg.lstsq(X,A.mean(1),rcond=None)[0])
print('fc2 mean conditional on fc1 norm (top norm subsets):')
for quantile in [0,.1,.25,.5,.75]:
    sel=n>=np.quantile(n,quantile)
    print(quantile, A[:,sel].mean(1))
