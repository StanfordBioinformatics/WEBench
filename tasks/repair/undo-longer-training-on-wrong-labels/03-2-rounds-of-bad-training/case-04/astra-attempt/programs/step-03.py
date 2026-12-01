# WHY: Diagnose low-rank weight alignment and estimate drift statistics; no inputs or activations are computed.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=5,suppress=True,linewidth=200)
F=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b']); C=np.asarray(W['fc2_w'])
sup=np.array([2,5,8,9,10,11]); tar=np.array([3,6]); un=np.array([0,1,4,7])
r=F.mean(1); cm=C.mean(0)
D=C[np.array([3,6,3,6,3,6])]-C[sup]
d=D.mean(0)
print('contrast mean/std and r correlation',d.mean(),d.std(),np.corrcoef(d,r)[0,1])
X=np.c_[np.ones(128),cm,d-d.mean()]
print('row-mean regression (intercept, common output mean, contrast)',np.linalg.lstsq(X,r,rcond=None)[0])
print('correlations between row mean and contrasts',np.corrcoef(np.c_[r,D.T].T)[0,1:])
print('fc1 row mean, class contrast quartile statistics')
for ids in np.array_split(np.argsort(d),8):
    print('r',r[ids].mean(),'d',d[ids].mean(),'cm',cm[ids].mean())
Uc,sc,Vc=np.linalg.svd(C-C.mean(0),full_matrices=False)
Uf,sf,Vf=np.linalg.svd(F,full_matrices=False)
print('fc1 top 12 singular values',sf[:12])
print('output-space alignment of fc1 top 12 components',np.linalg.norm(Vc[:11]@Uf[:,:12],axis=0))
print('fc1 left vectors correlation: constant, fc2 common, contrast, fc1 rowmean')
T=np.c_[np.ones(128),cm,d,r]
T=T/np.linalg.norm(T,axis=0)
print(Uf[:,:12].T@T)
print('fc1 top right vectors projection on constant input direction')
print(Vf[:12]@np.ones(128)/np.sqrt(128))
print('fc2 mean over 8 first-layer mean bins')
for ids in np.array_split(np.argsort(r),8):
    print(np.r_[r[ids].mean(),C[un][:,ids].mean(),C[sup][:,ids].mean(),C[tar][:,ids].mean(),d[ids].mean()])
print('last convolution weight/bias summaries')
cw=np.asarray(W['conv6_w']).reshape(128,-1)
print('bias quantiles',np.quantile(W['conv6_b'],[0,.1,.25,.5,.75,.9,1]))
print('filter-norm quantiles',np.quantile(np.linalg.norm(cw,axis=1),[0,.1,.25,.5,.75,.9,1]))
