# WHY: Analyze spatial covariance and Gaussian affine statistics from supplied summary statistics, not individual network activations.
import numpy as np
from scipy.special import ndtr
s=np.load("/work/source_arrays.npz")
t=np.load("/work/statistics.npz")
A,b=s["W"],s["b"]
m,C=t["mean"],t["covariance"]*16/15
v=np.diag(C)
sd=np.sqrt(np.maximum(v,1e-12))
corr=C/np.outer(sd,sd)
for dr,dc in [(0,1),(1,0),(1,1),(1,-1),(0,2),(2,0),(2,1),(3,0)]:
    vals=[]; weights=[]
    for r in range(8):
        for c in range(8):
            rr,cc=r+dr,c+dc
            if 0<=rr<8 and 0<=cc<8:
                i,j=8*r+c,8*rr+cc
                if min(v[i],v[j])>.005:
                    vals.append(corr[i,j]); weights.append(np.sqrt(v[i]*v[j]))
    print("Displacement",dr,dc,"pooled correlation",np.average(vals,weights=weights))
affine_mean=A@m+b
affine_var=np.einsum("ij,jk,ik->i",A,C,A)
prob=ndtr(affine_mean/np.sqrt(np.maximum(affine_var,1e-12)))
print("Affine mean quantiles",np.percentile(affine_mean,[0,10,25,50,75,90,100]))
print("Affine std quantiles",np.percentile(np.sqrt(affine_var),[0,10,25,50,75,90,100]))
print("Gaussian gate-probability quantiles",np.percentile(prob,[0,10,25,50,75,90,100]))
