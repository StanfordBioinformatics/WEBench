# WHY: Measure weight correlations and group contrasts, without evaluating inputs or hidden activations.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
targets=[1,2,5]; missing=[0,3,4,6,7,8,9,10,11]
np.set_printoptions(precision=4,suppress=True,linewidth=190)
print("fc2 weight row means:",B[:,:128].mean(1))
print("fc2 weight row std:",B[:,:128].std(1))
print("fc1 row-sum quantiles:",np.quantile(A[:,:128].sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles:",np.quantile(A[:,-1],[0,.1,.25,.5,.75,.9,1]))
m=B[missing].mean(0); t=B[targets].mean(0); d=t-m
print("Mean suppressed, retained, difference norms:",np.linalg.norm(m),np.linalg.norm(t),np.linalg.norm(d))
print("Suppression direction correlations:")
for name,v in [("fc1 bias",A[:,-1]),("fc1 row mean",A[:,:128].mean(1)),("fc1 row norm",np.linalg.norm(A[:,:128],axis=1)),("abs(fc1) row mean",np.abs(A[:,:128]).mean(1)),("fc2 mean",B[:,:128].mean(0))]:
    print(name,"cos",v@d[:128]/(np.linalg.norm(v)*np.linalg.norm(d[:128])),"corr",np.corrcoef(v,d[:128])[0,1])
print("Suppression d quantiles",np.quantile(d[:128],[0,.1,.25,.5,.75,.9,1]))
U,S,VT=np.linalg.svd(A,full_matrices=False)
print("fc1 top 16 singular values",S[:16])
print("fc1 left projections of difference",U[:,:16].T@(d[:128]/np.linalg.norm(d[:128])))
print("fc2 centered spectra",np.linalg.svd(B-B.mean(0),compute_uv=False))
P=np.eye(129)-np.outer(d,d)/(d@d)
BP=B@P
print("After projecting suppression direction, row norms",np.linalg.norm(BP-BP.mean(0),axis=1))
print("Projected fc2 Gram\n",(BP-BP.mean(0))@(BP-BP.mean(0)).T)
for gr,tg in zip(groups,targets):
    ms=[i for i in gr if i!=tg]
    print("Group",gr,"target",tg)
    print("target norm",np.linalg.norm(B[tg]),"missing mean norm",np.linalg.norm(B[ms].mean(0)),"target-minus-missing mean norm",np.linalg.norm(B[tg]-B[ms].mean(0)))
    print("missing centered norms",np.linalg.norm(B[ms]-B[ms].mean(0),axis=1))
print("Per hidden unit [index, fc1 row sum, fc1 bias, retained mean fc2, missing mean fc2, fc1 norm]")
for i in np.argsort(d[:128])[-24:]:
    print(i,*(float(x) for x in [A[i,:128].sum(),A[i,-1],t[i],m[i],np.linalg.norm(A[i,:128])]))
