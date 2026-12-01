# WHY: Audit the candidate solely through matrix products, ranks, and coefficient shifts, including its impact on unaffected output directions.
import numpy as np
w=np.load("/work/weights.npz"); p=np.load("/work/proxy.npz")
A=w["fc1_w"]; b=w["fc1_b"]; C=w["fc2_w"]; d=w["fc2_b"]
D1=p["U1"]@p["V1"]; D2=p["U2"]@p["V2"]
An=A+D1[:,:128]; Cn=C+D2[:,:128]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
J=np.eye(12)-np.ones((12,12))/12
H=np.eye(128)-np.ones((128,128))/128
for name,a,c in [("damaged",A,C),("proxy",An,Cn)]:
    T=J@c@H
    print(name,"CA rowmeans",(T@a).mean(1))
    print(name,"CA centered norms",np.linalg.norm(T@a@H,axis=1))
    print(name,"C hidden-column sum correlation with A rowmeans",
          np.corrcoef(c.mean(0),a.mean(1))[0,1])
    print(name,"C group q correlations to A means")
    for src,t in [([0,5,8],3),([4,9,11],10)]:
        z=T[t]-T[src].mean(0)
        print(t,np.corrcoef(z,a.mean(1))[0,1])
print("D1 singular values",np.linalg.svd(D1,compute_uv=False)[:14])
print("D2 row norms",np.linalg.norm(D2,axis=1))
print("Fc1 per-row delta norm quantiles",np.quantile(np.linalg.norm(D1,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("Unaffected C D1 norm / C A norm",
      np.linalg.norm(C[[1,2,6,7]]@D1[:,:128],axis=1)/np.linalg.norm(C[[1,2,6,7]]@A,axis=1))
print("C D1 means",(C@D1[:,:128]).mean(1))
print("original fc1 bias vs correction correlation",np.corrcoef(b,D1[:,-1])[0,1])
print("Output delta min,max by row",np.column_stack([D2[:,:128].min(1),D2[:,:128].max(1)]))
print("Factor max abs",{k:float(np.max(np.abs(p[k]))) for k in p.files})
