# WHY: Resolve group-specific coefficients through least squares between weight-derived directions.
import numpy as np
from scipy.stats import t
a=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
r=a.mean(1); n=v.std(0)
base=np.column_stack([np.ones(128),n,n*n,v.mean(0),np.linalg.norm(a-r[:,None],axis=1)])
groups=[[0,1,5,11],[2,3,7,8],[4,6,9,10]]
vc=v-v.mean(1,keepdims=True)
ds={j:4*vc[j]-vc[g].sum(0) for g in groups for j in g}
for target in groups[0]:
    d=np.column_stack([ds[target],ds[8],ds[10]])
    x=np.column_stack([base,d])
    cf=np.linalg.lstsq(x,r,rcond=None)[0]
    e=r-x@cf
    cov=np.linalg.inv(x.T@x)*(e@e/(128-x.shape[1]))
    se=np.sqrt(np.diag(cov))
    print("A",target,"coeffs",np.round(cf[-3:],6),"SE",np.round(se[-3:],6),
          "SSE",round(e@e,8),"direction corr\n",np.round(np.corrcoef(d.T),3))
# Summaries over disjoint input-coordinate sets, chosen solely from trunk weights.
trunkdirs={
    "conv6_bias":np.asarray(W["conv6_b"]),
    "conv6_norm":np.linalg.norm(np.asarray(W["conv6_w"]).reshape(128,-1),axis=1),
    "attn_q":np.asarray(W["attn_q"]),
    "fc1_colnorm":np.linalg.norm(a,axis=0)
}
x=np.column_stack([base,ds[0],ds[8],ds[10]])
for name,stat in trunkdirs.items():
    ids=np.argsort(stat)
    print("\nSplit by",name)
    for k in range(4):
        cols=ids[k*32:(k+1)*32]
        zz=a[:,cols].mean(1)
        cf=np.linalg.lstsq(x,zz,rcond=None)[0]
        print("quartile",k,"class-group coefficients",np.round(cf[-3:],6),
              "summary std",round(zz.std(),6))
