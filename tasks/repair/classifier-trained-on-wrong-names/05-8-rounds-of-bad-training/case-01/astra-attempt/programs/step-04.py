# WHY: Compare common-mode and group-contrast weight directions, including frozen-trunk weight norms, without evaluating any input.
import numpy as np
from scipy.optimize import nnls
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
lost=[0,2,4,5,6,7,8,9,11]; kept=[1,3,10]
groups=[[0,5,7,10],[2,6,11,1],[4,8,9,3]]
d=B[kept,:128].mean(0)-B[lost,:128].mean(0)
K=np.asarray(W["conv6_w"]).reshape(128,-1)
kn=np.linalg.norm(K,axis=1)
dirs={"ones":np.ones(128),"conv6_norm":kn,"conv6_norm_squared":kn**2,
      "abs_bias6":np.abs(W["conv6_b"]),
      "attn_q":np.asarray(W["attn_q"]),
      "A_column_norm":np.linalg.norm(A[:,:128],axis=0)}
print("conv6 rownorm quantiles",np.quantile(kn,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-sum quantiles",np.quantile(A[:,:128].sum(1),[0,.1,.25,.5,.75,.9,1]))
for name,v in dirs.items():
    u=A[:,:128]@v
    print(name,"corr with d",np.corrcoef(u,d)[0,1],"cosine",np.dot(u,d)/(np.linalg.norm(u)*np.linalg.norm(d)))
    print(" output-weight direction coefficients",np.round(B[:,:128]@u/np.linalg.norm(u),3))
print("d quantiles",np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
print("d negative/positive norms",np.linalg.norm(d[d<0]),np.linalg.norm(d[d>0]))
print("d vs overall output mean cosine",np.dot(d,B[:,:128].mean(0))/(np.linalg.norm(d)*np.linalg.norm(B[:,:128].mean(0))))
for g in groups:
    v=B[g[-1],:128]-B[g[:-1],:128].mean(0)
    print("group sink-minus-source",g,"norm",np.linalg.norm(v),"cos d",np.dot(v,d)/(np.linalg.norm(v)*np.linalg.norm(d)))
# Joint output-space geometry after centering only the two known common directions.
R=B[:,:128]
for label,p in [("ones",np.ones(128)),("d",d),("positive_d",np.maximum(d,0)),("A_ones",A[:,:128].sum(1))]:
    p=p/np.linalg.norm(p)
    Br=R-(R@p)[:,None]*p
    M=np.array([Br[g].mean(0) for g in groups])
    M-=M.mean(0)
    print("direction",label)
    print("row norms",np.round(np.linalg.norm(Br,axis=1),3))
    print("group-contrast projections on group centroids")
    for i,g in enumerate(groups):
        C=Br[g]-Br[g].mean(0)
        print(np.round(C@M.T,3))
