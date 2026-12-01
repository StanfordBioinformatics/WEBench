# WHY: Analyze the shared output-weight contrast using fc1 row statistics, not inputs or activations.
import numpy as np
from scipy.stats import spearmanr
D=np.load("/work/source_weights.npz"); H=np.load("/work/geometry.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]; q=H["q"]; G=H["G"]; T=H["T"]; L=H["L"]
d=q@B
r=A.sum(1); n=np.linalg.norm(A,axis=1)
m=B.mean(0)
mask=np.ones(128,dtype=bool); mask[[47,108,123]]=False
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for name,x in [("sumA",r),("normA",n),("biasA",b),("Bmean",m),("conv6bias product",A@D["conv6_b"]),("A attn product",A@D["attn_q"])]:
    print(name,"corr all/trim",np.corrcoef(x,d)[0,1],np.corrcoef(x[mask],d[mask])[0,1],
          "spearman",spearmanr(x,d).statistic)
print("bins of fc1 row sum: n, mean sum, mean qB, sd qB, mean all-B")
for low,hi in [(-10,-3),(-3,-2),(-2,-1),(-1,0),(0,1),(1,2),(2,3),(3,10)]:
    ix=mask&(r>=low)&(r<hi)
    print(low,hi,ix.sum(),r[ix].mean(),d[ix].mean(),d[ix].std(),m[ix].mean())
print("Quantiles qB",np.quantile(d,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("group contrast Gram with target and lost contrasts")
F=G@np.linalg.svd(np.ones((1,3)),full_matrices=True)[2][1:].T
Gout=F.T@B
Q=Gout.T@np.linalg.inv(Gout@Gout.T)@Gout
print("targetWithin group explained fraction",np.sum((T.T@B@Q)**2,1)/np.sum((T.T@B)**2,1))
print("lostWithin group explained fraction",np.sum((L.T@B@Q)**2,1)/np.sum((L.T@B)**2,1))
print("target contrasts on group rows", T.T@B@Gout.T@np.linalg.inv(Gout@Gout.T))
print("lost contrasts on group rows", L.T@B@Gout.T@np.linalg.inv(Gout@Gout.T))
print("qB vs group projection", d@Gout.T@np.linalg.inv(Gout@Gout.T))
print("fc2 singulars excluding shared q and common label means")
C=np.eye(12)-np.ones((12,12))/12-np.outer(q,q)
print(np.linalg.svd(C@B,compute_uv=False))
# Weight-only linear comparisons of the q contrast to affine fc1 row-statistic bases.
for X,name in [(np.c_[np.ones(128),r],"linear"),(np.c_[np.ones(128),r,np.maximum(r,0)],"hinge"),
               (np.c_[np.ones(128),r,n,b],"multistat")]:
    coef=np.linalg.lstsq(X[mask],d[mask],rcond=None)[0]
    residual=d-X@coef
    print(name,"coeff",coef,"residual trimmed std",residual[mask].std(),"norm",np.linalg.norm(residual[mask]))
    print("residual means by sum bin",[residual[mask&(r>=lo)&(r<hi)].mean() for lo,hi in [(-10,-2),(-2,0),(0,2),(2,10)]])
