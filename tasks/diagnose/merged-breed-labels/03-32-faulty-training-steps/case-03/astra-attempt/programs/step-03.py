# WHY: Compare permitted merge contrasts with fc1 weight directions; all targets and predictors are weight tensors, not network behavior.
import numpy as np
from scipy.stats import spearmanr
from itertools import product
v = np.asarray(W["fc2_w"])
f = np.asarray(W["fc1_w"])
b = np.asarray(W["fc1_b"])
r = f.mean(axis=1)
groups = [[0,1,3,6],[2,7,8,10],[4,5,9,11]]
C = np.column_stack([np.ones(128),v.T])
coef,res,rank,s = np.linalg.lstsq(C,r,rcond=None)
print("FC1 rowmean least-squares coefficients on FC2 rows:")
print(np.round(coef,6),"residual std",np.std(r-C@coef),"rank",rank)
coef2 = np.linalg.lstsq(C,b,rcond=None)[0]
print("FC1 bias coefficients:",np.round(coef2,5))
scores=[]
for states in product(*[[None]+g for g in groups]):
    if all(s is None for s in states):
        continue
    delta=np.zeros(12)
    for g,recv in zip(groups,states):
        if recv is not None:
            delta[g]-=1
            delta[recv]+=4
    z=delta@v
    corr=np.corrcoef(z,r)[0,1]
    rankcorr=spearmanr(z,r).statistic
    signcorr=np.corrcoef(np.sign(z),r)[0,1]
    scores.append((corr,rankcorr,signcorr,states))
print("\nTop candidates by Pearson correlation (None means healthy):")
for x in sorted(scores,key=lambda x:x[0],reverse=True)[:15]:
    print(x)
print("\nTop candidates by sign correlation:")
for x in sorted(scores,key=lambda x:x[2],reverse=True)[:10]:
    print(x)
u,s,vt = np.linalg.svd(f,full_matrices=False)
print("\nFC1 singular values:",np.round(s[:16],4))
print("Right singular-vector cosines with uniform input-feature direction:")
print(np.round(vt[:16].sum(axis=1)/np.sqrt(128),4))
print("Left singular-vector correlations with FC1 rowmean:")
print(np.round([np.corrcoef(u[:,i],r)[0,1] for i in range(12)],4))
print("FC2 to FC1 uniform-direction covariance:",np.round(v@r,5))
print("\nCandidates involving B->7 only / plus C:")
for states in [(None,7,None),(None,7,4),(None,7,5),(None,7,9),(None,7,11),(6,7,None),(0,7,None)]:
    print(next(x for x in scores if x[3]==states))
