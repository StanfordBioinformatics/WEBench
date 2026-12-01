# WHY: Test exact subspace relationships among weight tensors to distinguish analytic head edits from general updates.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/weight_analysis.npz"); r=np.load("/work/reference_heads.npz")
A,B,D,E=[z[k] for k in ["A","B","D1","D2"]]
H,K=r["Aref"],r["Bref"]
spaces={
 "source_fc2": B[:,:128].T,
 "reference_fc2": K[:,:128].T,
 "both_fc2": np.column_stack([B[:,:128].T,K[:,:128].T]),
 "fc2_delta": (K-B)[:,:128].T,
}
for name,X in spaces.items():
    u,s,v=np.linalg.svd(X,full_matrices=False);u=u[:,s>s[0]*1e-10]
    print("first-layer left residual fraction in",name,"rank",u.shape[1])
    print([round(np.linalg.norm(d-u@(u.T@d))/np.linalg.norm(d),6) for d in D])
rowspaces={
 "source_fc2": B,
 "reference_fc2": K,
 "both_fc2": np.vstack([B,K]),
}
for name,X in rowspaces.items():
    u,s,v=np.linalg.svd(X,full_matrices=False);v=v[s>s[0]*1e-10]
    print("final-layer row residual fraction in",name,"rank",len(v))
    print([round(np.linalg.norm(e-(e@v.T)@v)/np.linalg.norm(e),6) for e in E])
for j in [0,1,2,4,5,7,8,9]:
    U,s,V=np.linalg.svd(D[j],full_matrices=False)
    Z=V[:12]
    print("c",j,"fc1 rowspace bias projection",np.linalg.norm(Z[:,-1])**2,
          "ones projection",np.linalg.norm(Z[:,:128]@np.ones(128)/np.sqrt(128))**2)
    U,s,V=np.linalg.svd(E[j],full_matrices=False)
    print("fc2 leading right means",V[:3,:128].sum(axis=1)/np.sqrt(128),"leading bias",V[:3,-1])
