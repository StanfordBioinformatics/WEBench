# WHY: Compare independent head-weight and bias summaries, with algebraic nuisance projections.
import numpy as np
from scipy.stats import skew,kurtosis
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']; b=z['fc1_b']
m=F.mean(1); u,s,vt=np.linalg.svd(F-m[:,None],full_matrices=False)
for rank in [0,4,8,9,12,16]:
    for target_name,y0 in [('bias',b),('mean_minus_bias',m-.15*b),('mean_plus_bias',m+.1*b)]:
        Q=np.linalg.qr(np.column_stack([np.ones(128),u[:,:rank]]))[0]
        y=y0-Q@(Q.T@y0); X=V.T-Q@(Q.T@V.T)
        coef=np.linalg.lstsq(X,y,rcond=None)[0]
        err=y-X@coef
        se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.sum(err**2)/(128-12-Q.shape[1]))
        print(rank,target_name,'coef',coef,'se',se)
for name,predictors in [
    ('moments',np.column_stack([F.std(1),skew(F,axis=1),kurtosis(F,axis=1),V.mean(0),V.std(0),skew(V,axis=0)])),
    ('moments_svd9',np.column_stack([u[:,:9],F.std(1),skew(F,axis=1),kurtosis(F,axis=1),V.mean(0),V.std(0),skew(V,axis=0)]))
]:
    Q=np.linalg.qr(np.column_stack([np.ones(128),predictors]))[0]
    y=m-Q@(Q.T@m); X=V.T-Q@(Q.T@V.T)
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,'coef centered',coef-coef.mean())
for quant in [.33,.5,.67,1]:
    mask=F.std(1)<=np.quantile(F.std(1),quant)
    Q=np.linalg.qr(np.column_stack([np.ones(mask.sum()),u[mask,:6]]))[0]
    y=m[mask]-Q@(Q.T@m[mask]); X=V[:,mask].T-Q@(Q.T@V[:,mask].T)
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print('lower variance fraction',quant,'n',mask.sum(),'coefficients',coef)
