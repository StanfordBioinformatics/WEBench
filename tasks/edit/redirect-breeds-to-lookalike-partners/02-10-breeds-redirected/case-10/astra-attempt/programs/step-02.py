# WHY: Measure head-weight selectivity and fc1 weight geometry only; no activations or predictions are computed.
import numpy as np
from scipy.stats import skew
D=np.load("/work/original_head.npz")
A=D["fc2_w"]; b=D["fc2_b"]; U=D["fc1_w"]; v=D["fc1_b"]
C=A-A.mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("head singular values", np.linalg.svd(C,compute_uv=False))
print("head column skew quantiles",np.quantile(skew(C,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("head positive-count quantiles", np.quantile((C>0).sum(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-sum quantiles", np.quantile(U.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 positive-count quantiles", np.quantile((U>0).sum(1),[0,.1,.25,.5,.75,.9,1]))
print("corr fc1 row sum / head skew", np.corrcoef(U.sum(1),skew(C,axis=0))[0,1])
print("corr fc1 row sum / head col norm",np.corrcoef(U.sum(1),np.linalg.norm(C,axis=0))[0,1])
print("fc1 row norm quantiles", np.quantile(np.linalg.norm(U,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias corr row sum",np.corrcoef(v,U.sum(1))[0,1])
print("head col-mean corr row sum",np.corrcoef(A.mean(0),U.sum(1))[0,1])
print("head row bias corr centered norm sq", np.corrcoef(b,np.sum(C*C,1))[0,1])
print("classwise positive and negative centered weight energy:")
for i in range(20):
    print(i, np.linalg.norm(np.maximum(C[i],0)),np.linalg.norm(np.minimum(C[i],0)), C[i].mean())
print("largest-head-column details: index, head skew, fc1 row sum/norm, head column")
for j in np.argsort(np.linalg.norm(C,axis=0))[-12:]:
    print(j, skew(C[:,j]), U[j].sum(),np.linalg.norm(U[j]), C[:,j])
# Pairwise geometry in the metric induced by the fc1 weight matrix.
M=U@U.T
K=C@M@C.T
kn=np.sqrt(np.diag(K))
print("pair cosines: ordinary vs fc1-weight metric")
for s,t in D["redirect"].astype(int):
    print(s,t, np.dot(C[s],C[t])/np.linalg.norm(C[s])/np.linalg.norm(C[t]), K[s,t]/kn[s]/kn[t])
print("positive fc1 row-pair cosine quantiles",np.quantile((M/np.sqrt(np.outer(np.diag(M),np.diag(M))))[np.triu_indices(128,1)],[0,.1,.5,.9,1]))
