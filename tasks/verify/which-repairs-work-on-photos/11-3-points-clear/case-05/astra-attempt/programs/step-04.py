# WHY: Analyze whether candidate edits remove dominant source-weight modes or alter group-specific output contrasts.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
ua,sa,va=np.linalg.svd(A,full_matrices=False)
ub,sb,vb=np.linalg.svd(B,full_matrices=False)
print("Source A spectrum",sa[:20])
print("Source B spectrum",sb)
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
for j in range(10):
    C=A+D1[j]; E=B+D2[j]
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCANDIDATE",j)
    print("A spectrum",np.linalg.svd(C,compute_uv=False)[:10])
    print("D1/A innerproduct",np.sum(D1[j]*A),"D2/B innerproduct",np.sum(D2[j]*B))
    print("D1 leading left alignments to A modes\n",np.abs(u[:,:2].T@ua[:,:6]))
    print("D1 leading right alignments to A modes\n",np.abs(v[:2]@va[:6].T))
    print("D1 leading projected A",u[:,:2].T@A@v[:2].T)
    print("B row weight means",E[:,:-1].mean(axis=1))
    print("D2 bias",D2[j][:,-1])
    print("Group row mean norms",[np.linalg.norm(E[g,:-1].mean(axis=0)) for g in groups])
    print("Group contrast norms",[np.linalg.norm(E[g]-E[g].mean(axis=0)) for g in groups])
print("\nSource B row weight means",B[:,:-1].mean(axis=1))
for j in [1,3,4,6,7,2]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("D1",j,"left sign counts",[(np.sum(u[:,k]>0),np.min(u[:,k]),np.max(u[:,k])) for k in range(2)],
          "right means",v[:2,:-1].mean(axis=1),"right biases",v[:2,-1])
