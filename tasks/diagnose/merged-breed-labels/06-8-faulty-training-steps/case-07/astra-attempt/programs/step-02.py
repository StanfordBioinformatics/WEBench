# WHY: Compare weight-derived hidden-unit statistics with output weights to detect coordinated head updates.
import numpy as np
from scipy.stats import spearmanr
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
stats=np.array([A.mean(1),np.median(A,axis=1),A.std(1),a,
                np.mean(np.sort(A,axis=1)[:,16:-16],axis=1)])
print("fc1 row mean quantiles:",np.percentile(stats[0],[0,10,25,50,75,90,100]))
print("correlations with fc2 rows (rows: mean, median, std, bias, trimmed mean):")
print(np.corrcoef(stats,V)[:5,5:])
X=np.column_stack([np.ones(128),V.T])
print("OLS weight-statistic coefficients [intercept, units 0..11]:")
for s in stats:
    coef=np.linalg.lstsq(X,s,rcond=None)[0]
    print(coef, "resid std",np.std(s-X@coef))
U,S,VT=np.linalg.svd(A,full_matrices=False)
print("fc1 singular values",S[:25])
print("column-mean alignment of first left singular vectors",U[:,:12].T@A.mean(1))
print("fc2 correlations with fc1 means, controlling fc2 column mean and norm")
base=np.column_stack([np.ones(128),V.mean(0),np.linalg.norm(V-V.mean(0),axis=0)])
vr=V.T-base@np.linalg.lstsq(base,V.T,rcond=None)[0]
sr=stats.T-base@np.linalg.lstsq(base,stats.T,rcond=None)[0]
print(np.corrcoef(sr.T,vr.T)[:5,5:])
print("Group contrast correlations with fc1 mean:")
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
for G in groups:
    D=V[G]-V[G].mean(0)
    print(G, np.corrcoef(stats[0],D)[0,1:])
