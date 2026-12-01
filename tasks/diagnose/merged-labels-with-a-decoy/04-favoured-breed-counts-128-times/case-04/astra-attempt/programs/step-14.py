# WHY: Check the weight-shift diagnosis against several alternative weight-only measures of original class strength.
import numpy as np
H=np.load("/work/head.npz")
U,V=H["U"],H["V"]
Dg=np.load("/work/diagnosis_comparison.npz")
keys,D=Dg["keys"],Dg["shifts"]
L,s,R=np.linalg.svd(U,full_matrices=False)
Vc=V-V.mean(1,keepdims=True)
features={
    "constant only":None,
    "row standard deviation":V.std(1),
    "interquartile width":np.quantile(V,.75,axis=1)-np.quantile(V,.25,axis=1),
    "central 80-percent width":np.quantile(V,.9,axis=1)-np.quantile(V,.1,axis=1),
    "fc1 composition norm":np.linalg.norm(V@U,axis=1),
    "centered fc1 composition norm":np.linalg.norm(Vc@U,axis=1),
}
for rank in [4,8,12,20]:
    features["fc1 signal norm rank "+str(rank)]=np.linalg.norm(Vc@L[:,:rank],axis=1)
m=V.mean(1)
for name,f in features.items():
    X=np.ones((12,1)) if f is None else np.c_[np.ones(12),f]
    Q=np.eye(12)-X@np.linalg.pinv(X)
    res=(m[None,:]-D)@Q
    scores=np.sum(res*res,axis=1)
    best={}
    for key,score in zip(map(tuple,keys),scores):
        if key not in best or score<best[key]:best[key]=score
    top=sorted(best.items(),key=lambda v:v[1])[:3]
    print(name,[(key,round(np.sqrt(val/12),6)) for key,val in top])
# Save the inferred class-to-training-label matrix, preserving all supplied arrays.
labels=np.arange(12)
labels[[5,6,9,11]]=6
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.0
np.savez("/work/answer.npz",M=M)
print("Saved labels:",labels.tolist())
print("M dtype, shape, row sums:",M.dtype,M.shape,M.sum(1))
