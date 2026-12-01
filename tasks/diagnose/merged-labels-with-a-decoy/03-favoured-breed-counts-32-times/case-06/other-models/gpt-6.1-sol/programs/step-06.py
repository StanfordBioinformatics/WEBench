# WHY: Regress parameter summaries only onto output-weight rows, checking whether all three source breeds support each proposed merge.
import numpy as np
from scipy.stats import spearmanr
A=np.asarray(W['fc2_w']); H=np.asarray(W['fc1_w']); d=np.asarray(W['fc1_b'])
Q=np.c_[np.ones(128),A.T]
for name,z in [('fc1 mean',H.mean(1)),('fc1 median',np.median(H,axis=1)),('fc1 bias',d)]:
    coef=np.linalg.lstsq(Q,z,rcond=None)[0]
    err=z-Q@coef
    se=np.sqrt(err@err/(128-13)*np.diag(np.linalg.inv(Q.T@Q)))
    print(name,"intercept",round(coef[0],5),"R2",round(1-err.var()/z.var(),4))
    print("class: coef se")
    for i in range(12):print(i,round(coef[i+1],5),round(se[i+1],5))
print("fc1 mean-bias correlation",np.corrcoef(H.mean(1),d)[0,1],spearmanr(H.mean(1),d).statistic)
print("Bias tails: unit, bias, rowmean, A11-mean, A2-mean, A4-mean")
D=np.array([A[11]-A[[0,1,5]].mean(0),A[2]-A[[3,7,8]].mean(0),A[4]-A[[6,9,10]].mean(0)]).T
for j in np.r_[np.argsort(d)[:12],np.argsort(d)[-12:]]:
    print(j,round(d[j],4),round(H[j].mean(),4),np.round(D[j],3))
# Check nonlinear contrast ranks, still against weights only.
for m in range(1,8):
    v=D[:,[(m>>i)&1==1 for i in range(3)]].sum(1)
    print("mask",m,"sign-correlation to bias",round(np.corrcoef(np.sign(v-np.median(v)),d)[0,1],4),
          "rank-correlation to bias",round(spearmanr(v,d).statistic,4))
