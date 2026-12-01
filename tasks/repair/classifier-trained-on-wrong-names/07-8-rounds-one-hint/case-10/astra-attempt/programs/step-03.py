# WHY: Compare head-weight directions and label-group statistics to separate common-mode drift from class structure.
import numpy as np
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; B=W["fc2_w"]; a=W["fc1_b"]; b=W["fc2_b"]
m=A.mean(1); n=B.mean(1)
Ac=A-m[:,None]; Bc=B-n[:,None]
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
targets=[3,2,5]
print("fc1 mean distribution",np.quantile(m,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("fc2 weight row quantiles")
print(np.quantile(B,[0,.05,.25,.5,.75,.95,1],axis=1).T)
print("fc2 centered row gram\n",Bc@Bc.T)
print("fc2 means centered over classes\n",n-n.mean())
print("correlations fc1 rowmean / fc2 rows", np.corrcoef(np.vstack([m,B]))[0,1:])
cols={
    "fc1 bias":a,
    "fc1 norm":np.linalg.norm(Ac,axis=1),
    "fc2 colmean":B.mean(0),
    "fc2 colnorm":np.linalg.norm(B,axis=0),
    "fc2 colmax":B.max(0),
    "fc2 targetmean":B[targets].mean(0),
    "fc2 othmean":B[[i for i in range(12) if i not in targets]].mean(0),
    "conv6 bias":W["conv6_b"],
}
for k,v in cols.items():
    print(k,"correlation with fc1 rowmean",np.corrcoef(m,v)[0,1],"mean/std",v.mean(),v.std())
print("hidden neuron table: index, A mean, A bias, A centered norm, B colmean, B targets, B max, B argmax")
tab=np.column_stack([np.arange(128),m,a,np.linalg.norm(Ac,axis=1),B.mean(0),B[targets].T,B.max(0),B.argmax(0)])
print(tab[np.argsort(m)])
for name,X in [("fc1",A),("fc1c",Ac),("fc2",B),("fc2c",Bc)]:
    u,s,v=np.linalg.svd(X,full_matrices=False)
    print(name,"leading singularvals",s[:12])
    if name.startswith("fc2"):
        print("left leading",u[:,:4])
        print("right correlations with ones,fc1means,fc2colmean\n",np.column_stack([v[:6]@np.ones(128)/np.sqrt(128),v[:6]@m/np.linalg.norm(m),v[:6]@B.mean(0)/np.linalg.norm(B.mean(0))]))
    else:
        print("left overlaps mean1",u[:,:12].T@m/np.linalg.norm(m))
        print("right overlaps ones",v[:12]@np.ones(128)/np.sqrt(128))
