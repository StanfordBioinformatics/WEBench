# WHY: Test weight-only alignment of fc1 row shifts with the three putative merge contrasts, including an independent bias check.
import numpy as np
from scipy.stats import spearmanr
from itertools import combinations
A=np.array(W['fc2_w']); H=np.array(W['fc1_w']); d=np.array(W['fc1_b'])
groups=[[0,1,5,11],[2,3,7,8],[4,6,9,10]]
targets=[11,2,4]
D=np.array([A[t]-A[[j for j in group if j!=t]].mean(0) for group,t in zip(groups,targets)]).T
S=H.sum(1)
print("contrast std",D.std(0))
print("contrast correlations\n",np.round(np.corrcoef(D.T),3))
for name,z in [("fc1 mean",H.mean(1)),("fc1 median",np.median(H,axis=1)),("fc1 bias",d),
               ("fc1 mean+bias",H.mean(1)+d)]:
    print("\n",name)
    print("pairwise Pearson",np.round([np.corrcoef(z,x)[0,1] for x in D.T],4))
    print("pairwise Spearman",np.round([spearmanr(z,x).statistic for x in D.T],4))
    Q=np.c_[np.ones(128),D]
    beta=np.linalg.lstsq(Q,z,rcond=None)[0]
    residual=z-Q@beta
    se=np.sqrt(np.sum(residual**2)/(128-4)*np.diag(np.linalg.inv(Q.T@Q)))
    print("joint beta",np.round(beta,5),"SE",np.round(se,5),"R2",1-np.var(residual)/np.var(z))
print("\nFixed sums, alignment with fc1 sum and bias")
for mask in range(1,8):
    sel=[i for i in range(3) if mask>>i&1]
    v=D[:,sel].sum(1)
    print(sel,"fc1 sum P/S",round(np.corrcoef(S,v)[0,1],4),round(spearmanr(S,v).statistic,4),
          "bias P/S",round(np.corrcoef(d,v)[0,1],4),round(spearmanr(d,v).statistic,4))
print("\nClass-wise bias and fc1 sum correlations")
print(np.round(np.array([[np.corrcoef(x,z)[0,1] for z in [S,d]] for x in A]),4))
# All are comparisons between parameter tensors, not network behavior.
