# WHY: Compare output weights with incoming-weight summaries to distinguish broad row shifts from class-specific structure.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
V=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
s=A.sum(1); norm=np.linalg.norm(A,axis=1)
print("fc1 row norm quantiles:",np.quantile(norm,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-sum and norm correlations with fc2 rows:")
for j in range(12):
    print(j,"sum corr",round(np.corrcoef(V[j],s)[0,1],4),"norm corr",round(np.corrcoef(V[j],norm)[0,1],4),
          "sum weighted",round(V[j]@s/np.linalg.norm(s),4),"positive incoming weighted",round(V[j]@np.maximum(s,0)/np.linalg.norm(np.maximum(s,0)),4))
for description, ids in [
    ("negative incoming sums",np.where(s<0)[0]),
    ("positive incoming sums",np.where(s>=0)[0]),
    ("top 64 incoming sums",np.argsort(s)[-64:]),
    ("top 32 incoming sums",np.argsort(s)[-32:]),
    ("top 64 incoming norms",np.argsort(norm)[-64:]),
    ("bottom 32 incoming norms",np.argsort(norm)[:32])]:
    print(description,"n",len(ids))
    print("means",V[:,ids].mean(1))
    print("positive means",np.maximum(V[:,ids],0).mean(1))
    print("max",V[:,ids].max(1))
print("weight-row quantiles")
print(np.quantile(V,[0,.1,.5,.8,.9,.95,.98,1],axis=1).T)
print("SVD fc2 singular values",np.linalg.svd(V,compute_uv=False))
print("Biases",b)
