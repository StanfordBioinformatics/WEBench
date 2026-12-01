# WHY: Compare output weight distributions after an analytic first-layer mean-drift correction; these are weight statistics, not activations.
import numpy as np
from scipy.stats import trim_mean
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W['fc1_w']; B=W['fc2_w']; a=W['fc1_b']
z=np.load('/work/mean_drift_analysis.npz'); D=z['D']; co=z['co']
u=.85*(D[[0,3]].T @ co[1:3,:128].mean(1))
A0=A-u[:,None]
lost=[0,1,3,7,8,10]; rec=[2,4]; dogs=[5,6,9,11]
print('A0 mean/std',A0.mean(),A0.std())
print('Column common B vs group B correlations')
print(np.corrcoef(np.stack([B.mean(0),B[lost].mean(0),B[rec].mean(0),B[dogs].mean(0),A.mean(1),A0.mean(1)])))
for mask,name in [(np.ones(128,dtype=bool),'all'),
                  (A0.mean(1)>-.02,'A0 row mean > -.02'),
                  (A0.mean(1)>-.01,'A0 row mean > -.01'),
                  (A0.mean(1)<=-.02,'A0 row mean <= -.02'),
                  (np.abs(B.mean(0)-np.median(B.mean(0)))<.04,'non-extreme common B')]:
    print('\n',name,mask.sum())
    for ids,label in [(lost,'lost'),(rec,'rec'),(dogs,'dogs')]:
        v=B[np.ix_(ids,mask)].ravel()
        print(label,'mean',v.mean(),'trimmed',trim_mean(v,.1),'quantiles',np.quantile(v,[.05,.1,.25,.5,.75,.9,.95]))
    print('row q90',np.quantile(B[:,mask],.9,axis=1))
print('First-layer correction neuronwise norm',np.linalg.norm(u)*np.sqrt(128))
print('Most changed neurons: j, u, A mean, A0 mean, B mean')
for j in np.argsort(u)[-12:]:
    print(j,u[j],A[j].mean(),A0[j].mean(),B[:,j].mean())
