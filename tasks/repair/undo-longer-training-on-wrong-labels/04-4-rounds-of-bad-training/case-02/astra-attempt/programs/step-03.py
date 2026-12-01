# WHY: Analyze weight-only row/column statistics and cross-layer associations; no input or activation is evaluated.
import numpy as np
from scipy import stats
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']
lost=np.array([0,1,3,7,8,10]); recv=np.array([2,4]); unaffected=np.array([5,6,9,11])
Ac=A-A.mean(1,keepdims=True)
print('A column means',np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print('A centered row singular values',np.linalg.svd(Ac,compute_uv=False)[:16])
print('A row mean total std',A.mean(1).std())
X=np.c_[np.ones(128),B.T]
coef=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
print('A row mean regressed on B: intercept and coefficients',coef)
print('residual std',np.std(A.mean(1)-X@coef))
coef_b=np.linalg.lstsq(X,a,rcond=None)[0]
print('A bias regressed on B:',coef_b)
print('bias residual std',np.std(a-X@coef_b))
# Cross-layer projection removes the raw row means to expose class-direction structure.
BB=B-B.mean(0)
D=BB@Ac
print('B A_centered row correlations\n',np.corrcoef(D))
print('B A_centered row norms',np.linalg.norm(D,axis=1))
print('B row affinity with A left singular modes')
u,s,v=np.linalg.svd(A,full_matrices=False)
print((BB@u[:,:12]/np.linalg.norm(BB,axis=1)[:,None]).round(3))
print('trunk final weight/bias stats')
for k in ['conv5_w','conv5_b','conv6_w','conv6_b','attn_q']:
    z=W[k]
    print(k, 'quantiles',np.quantile(z,[0,.1,.25,.5,.75,.9,1]))
# Group neurons by first-layer weight statistics, not by activation.
for mask,name in [(A.std(1)<.06,'low A row std'),(A.std(1)>=.06,'high A row std'),(A.mean(1)<-.015,'negative row mean'),(A.mean(1)>.01,'positive row mean')]:
    print(name,mask.sum())
    print('B row means',B[:,mask].mean(1))
    print('B row q80',np.quantile(B[:,mask],.8,axis=1))
    print('B row q95',np.quantile(B[:,mask],.95,axis=1))
