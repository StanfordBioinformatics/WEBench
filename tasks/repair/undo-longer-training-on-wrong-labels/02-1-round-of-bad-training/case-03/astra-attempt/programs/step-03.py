# WHY: Quantify a known relabelling direction and row-distribution shifts using weights only.
import numpy as np
from scipy.stats import skew
D=np.load("/work/source_weights.npz")
A,b,B,c=(D[k] for k in ("fc1_w","fc1_b","fc2_w","fc2_b"))
M=D["mislabel_matrix"]; d=M.sum(0)-1
m=A.mean(1)
v=B.T@d
v-=v.mean()
coef=np.dot(v,m-m.mean())/np.dot(v,v)
print("label-count change",d)
print("first-layer coefficient",coef)
print("alignment corr",np.corrcoef(v,m)[0,1])
print("row mean stdev before/after",m.std(),(m-coef*v).std())
print("estimated first-layer shift quantiles",np.quantile(coef*v,[0,.1,.25,.5,.75,.9,1]))
print("B row quantiles and skew")
for j in range(12):
    print(j,np.round(np.quantile(B[j],[0,.05,.1,.25,.5,.75,.9,.95,1]),5),"skew",round(skew(B[j]),3))
print("B column sd quantiles", np.quantile(B.std(0),[0,.1,.25,.5,.75,.9,1]))
stats=np.array([m,b,np.linalg.norm(A,axis=1),B.mean(0),B.std(0),B.max(0),B.min(0)])
print("Correlation [Amean, Abias, Anorm, Bmean, Bsd, Bmax, Bmin]\n",np.round(np.corrcoef(stats),3))
print("Row means of B, by column-Bsd quartile")
bins=np.quantile(B.std(0),[0,.25,.5,.75,1.000])
for q in range(4):
    mask=(B.std(0)>=bins[q]) & (B.std(0)<=bins[q+1])
    print(q,mask.sum(), np.round(B[:,mask].mean(1),5))
print("A mean regression on B rows + intercept")
X=np.column_stack((np.ones(128), B.T))
print(np.linalg.lstsq(X,m,rcond=None)[0])
print("fc1-b regression on B rows + intercept")
print(np.linalg.lstsq(X,b,rcond=None)[0])
