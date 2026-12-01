# WHY: Fit statistical models between weight tensors, not activations or examples, to estimate low-rank damage directions.
import numpy as np
from scipy.stats import spearmanr
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; B=w['fc2_w']
am=A.mean(1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
missing=[1,2,5,6,7,10]; unaffected=[3,4,8,9]
cat=B[0]-B[[5,7,10]].mean(0)
dog=B[11]-B[[1,2,6]].mean(0)
C=np.c_[cat,dog]
for name,X in [
    ('contrasts',C),
    ('sumcontrast',C.sum(1)[:,None]),
    ('sink rows',B[[0,11]].T),
    ('all rows',B.T),
    ('tanh contrasts',np.tanh(C/.1)),
    ('relative contrasts',C/(np.linalg.norm(B,axis=0)[:,None]+.1)),
]:
    Xc=X-X.mean(0)
    coef=np.linalg.lstsq(np.c_[np.ones(128),Xc],am,rcond=None)[0]
    pred=np.c_[np.ones(128),Xc]@coef
    print(name,"coef",coef,"r2",1-np.var(am-pred)/np.var(am),"pred std",np.std(pred))
    print("residual correlations B",np.array([np.corrcoef(am-pred,b)[0,1] for b in B]))
print("contrast correlations with row mean",np.corrcoef(np.c_[am,C].T))
print("A projection onto centered contrasts: each input-column mean/std/min/max of coefficients")
X=np.c_[np.ones(128),C-C.mean(0)]
coef=np.linalg.lstsq(X,A,rcond=None)[0]
print(np.c_[coef.mean(1),coef.std(1),coef.min(1),coef.max(1)])
print("coefficient contrast correlation",np.corrcoef(coef[1:]))
print("contrast coefficient quantiles",np.quantile(coef[1:],[0,.1,.25,.5,.75,.9,1],axis=1))
print("B row mean weighted by fc1 norm, positive rowmean, biases")
for weight in [np.ones(128),np.linalg.norm(A,axis=1),np.maximum(am,0),np.maximum(am+.015,0),np.maximum(am+.03,0)]:
    print(B@weight/weight.sum())
print("B row mean by own row quantiles; masked relative outgoing ranks")
ranks=B.argsort(0).argsort(0)
for j in range(12):
    print(j, [np.mean(B[j,ranks[j]>=k]) if np.any(ranks[j]>=k) else np.nan for k in [0,6,9,11]],
          [int(np.sum(ranks[j]>=k)) for k in [6,9,11]])
print("Centered B covariance eigenvalues",np.linalg.eigvalsh(np.cov(B)))
