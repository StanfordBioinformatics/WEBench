# WHY: Fit relationships between weight tensors only to characterize the low-rank drift and its feature direction.
import numpy as np
from scipy.linalg import svd
D=np.load('/work/source_head.npz')
A=D['fc1_w']; B=D['fc2_w']; b=D['fc1_b']
src=np.array([0,4,5,6,8,11]); tar=np.array([3,9]); una=np.array([1,2,7,10])
s=B[src].mean(0)-B[tar].mean(0)
strength=np.linalg.norm(B-B.mean(0),axis=0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
# Control for overall output connectivity, which distinguishes weak/dead units.
X=np.c_[np.ones(128),strength,strength**2,B.mean(0),s]
coef=np.linalg.lstsq(X,A,rcond=None)[0]
print('row-mean regression coefficients [constant,strength,strength^2,Bmean,contrast]')
print(coef.mean(1))
print('contrast feature coefficients quantiles',np.quantile(coef[-1],[0,.1,.25,.5,.75,.9,1]))
print('contrast feature coefficient mean/std',coef[-1].mean(),coef[-1].std())
print('corr contrast coefficients with fc1 col mean and norm',np.corrcoef(np.r_[coef[-1][None,:],A.mean(0)[None,:],np.linalg.norm(A,axis=0)[None,:]]))
print('row mean residual std',np.std(A.mean(1)-X@coef.mean(1)))
# Separate each of the two mislabelling groups.
cat=B[[0,5,6]].mean(0)-B[9]
dog=B[[4,8,11]].mean(0)-B[3]
X2=np.c_[np.ones(128),strength,strength**2,B.mean(0),cat,dog]
coef2=np.linalg.lstsq(X2,A,rcond=None)[0]
print('separate contrast coefficients, mean/std',np.c_[coef2.mean(1),coef2.std(1)])
print('cat,dog coefficient correlation',np.corrcoef(coef2[-2:]))
# Individual output class relationships.
X3=np.c_[np.ones(128),strength,strength**2,B.mean(0),(B-B.mean(0)).T[:,:11]]
C=np.linalg.lstsq(X3,A,rcond=None)[0]
beta=np.r_[C[4:].mean(1),0]; beta-=beta.mean()
print('class coefficients for A row mean, zero-sum gauge',beta)
print('fc1 bias regression on same features',np.linalg.lstsq(X2,b,rcond=None)[0])
print('fc1 row-mean correlations with contrast within strength bins')
for lo,hi in [(0,.20),(.20,.24),(.24,.28),(.28,1)]:
    ix=(strength>=lo)&(strength<hi)
    print(lo,hi,ix.sum(),np.corrcoef(s[ix],A.mean(1)[ix])[0,1],np.polyfit(s[ix],A.mean(1)[ix],1))
np.savez('/work/weight_regressions.npz',coef=coef,coef2=coef2,beta=beta,strength=strength,contrast=s)
