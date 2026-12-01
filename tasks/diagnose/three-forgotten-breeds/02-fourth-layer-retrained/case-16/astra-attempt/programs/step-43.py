# WHY: Compare stable pairwise class contrasts in conv4's weight-only normalization residual.
import numpy as np
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz')
m=np.load('/work/normalization_metrics.npz');a=np.load('/work/analytic_scales.npz')
P=np.load('/work/class_directions.npz')['P']
G=P@P.T;corr=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
priors=[]
for sc in [.5,.6,.7,.8]:
    for key in ['cov_0','cov_0.5','cov_1']:
        priors.append(sc*m[key]+.8*m['beta3'])
priors += [a[k] for k in a.files if k.startswith('mu_')]
scores=np.array([P@(w['conv4_b']+s['D']@v) for v in priors])
print('For each unit: similar-unit contrasts; negative values indicate disadvantage.')
for j in range(16):
    near=[int(k) for k in np.argsort(-corr[j]) if k!=j and corr[j,k]>.4]
    rows=[]
    for k in near:
        d=(scores[:,j]-scores[:,k])/np.linalg.norm(P[j]-P[k])
        rows.append((k,round(float(corr[j,k]),2),np.round(np.quantile(d,[0,.5,1]),2).tolist()))
    print(j,rows)
# Report the designated close pairs without fitting to any EXECUTE result.
for j,k in [(0,14),(1,14),(2,10),(5,15),(6,8)]:
    d=(scores[:,j]-scores[:,k])/np.linalg.norm(P[j]-P[k])
    print('contrast',j,k,'negative fraction',np.mean(d<0),'median',np.median(d))
