# WHY: Analyze products, decompositions, and least-squares relationships between supplied weight tensors only.
import numpy as np
D=np.load("/work/weights.npz")
A=D["fc2_w"]; F=D["fc1_w"]; b=D["fc1_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Output-row correlations")
print(np.corrcoef(A))
X=A.T
for lam in [0,.01,.05,.1,.25]:
    coef=np.linalg.solve(X.T@X+lam*np.eye(12),X.T@F)
    print("ridge",lam,"class coefficient means",coef.mean(1))
    print("coefficient stds",coef.std(1))
U,s,Vt=np.linalg.svd(F,full_matrices=False)
print("fc1 singular values",s[:20])
for i in range(8):
    v=Vt[i]; u=U[:,i]
    if v.mean()<0: v=-v; u=-u
    print("PC",i,"singular",s[i],"right mean/std",v.mean(),v.std(),"positive fraction",(v>0).mean())
    print("output alignment",A@u)
    print("ridge coeff",np.linalg.solve(X.T@X+.05*np.eye(12),X.T@u))
print("fc6 channel weight-norm and bias weight directions")
C=D["conv6_w"]; cb=D["conv6_b"]
dirs={"uniform":np.ones(128),"c6norm":np.linalg.norm(C.reshape(128,-1),axis=1),"c6absbias":np.abs(cb),"c6posbias":np.maximum(cb,0)}
for name,v in dirs.items():
    v=v/np.linalg.norm(v)
    z=F@v
    print(name,"A-product",A@z,"LScoef",np.linalg.solve(X.T@X+.05*np.eye(12),X.T@z))
print("conv6 bias quantiles",np.quantile(cb,[0,.1,.25,.5,.75,.9,1]))
