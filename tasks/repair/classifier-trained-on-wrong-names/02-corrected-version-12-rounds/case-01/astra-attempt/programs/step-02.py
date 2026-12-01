# WHY: Measure weight-only common modes, class contrasts, and cross-layer alignment to diagnose the fault.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
donors=[0,1,2,4,5,6,9,10,11]; targets=[3,7,8]
print("fc2 row quantiles\n",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("fc2 positive counts", (B>0).sum(1))
print("fc1 row-sum quantiles",np.quantile(A.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norms quantiles",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 mean donor / target cos", np.dot(B[donors].mean(0), B[targets].mean(0))/(np.linalg.norm(B[donors].mean(0))*np.linalg.norm(B[targets].mean(0))))
names=["A sum","A bias","A norm","B donor mean","B target mean","B all mean","B donor std","B target std"]
vectors=[A.sum(1),a,np.linalg.norm(A,axis=1),B[donors].mean(0),B[targets].mean(0),B.mean(0),B[donors].std(0),B[targets].std(0)]
print("correlation names",names)
print(np.corrcoef(vectors))
print("cross layer B@A row norms",np.linalg.norm(B@A,axis=1))
for g in groups:
    t=[i for i in g if i in targets][0]
    d=[i for i in g if i!=t]
    print("group",g,"donor mean norm",np.linalg.norm(B[d].mean(0)),"donor diff norms",np.linalg.norm(B[d]-B[d].mean(0),axis=1))
    print("recipient donor mean dot",B[t]@B[d].mean(0))
print("B centered singular",np.linalg.svd(B-B.mean(0),compute_uv=False))
u,s,v=np.linalg.svd(B-B.mean(0),full_matrices=False)
print("B centered top left singular\n",u[:,:5])
print("B donor singular",np.linalg.svd(B[donors],compute_uv=False))
print("cross layer cos\n",(B@A)@(B@A).T/np.outer(np.linalg.norm(B@A,axis=1),np.linalg.norm(B@A,axis=1)))
# A table of hidden-unit weight summaries, not activations.
order=np.argsort(B[donors].mean(0))
print("unit, A.sum, A.bias, A.norm, Bdonor.mean, Btarget.mean, Bstd")
for i in order[::4]:
    print(i,*[round(float(v[i]),4) for v in [A.sum(1),a,np.linalg.norm(A,axis=1),B[donors].mean(0),B[targets].mean(0),B.std(0)]])
for name in ["conv5_w","conv5_b","conv6_w","conv6_b"]:
    z=np.asarray(W[name])
    print(name,"mean/std/min/max",z.mean(),z.std(),z.min(),z.max())
print("conv6 bias",W["conv6_b"])
