# WHY: Analyze singular components and label-group contrasts using weight matrices only.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=(Z[k] for k in ("A","B","D1","D2"))
np.set_printoptions(precision=4,suppress=True,linewidth=200)
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
merged=np.array([0,5,7])
others=np.array([1,2,3,4,6,8,9,10,11])
G=np.zeros((3,12))
for k,idx in enumerate(groups): G[k,idx]=.25
P=np.eye(12)-G.T@G*4
print("source A singular values",np.linalg.svd(A,compute_uv=False)[:16])
print("source B singular values",np.linalg.svd(B,compute_uv=False))
for j in [2,5,6]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    aa=u[:,0]@A@v[0]
    print("rank1 candidate",j,"singular edit",s[0],"source coefficient",aa,"ratio",s[0]/aa)
    print("cos with A v",u[:,0]@(A@v[0])/np.linalg.norm(A@v[0]))
    print("cos with A.T u",v[0]@(A.T@u[:,0])/np.linalg.norm(A.T@u[:,0]))
    print("u stats",u[:,0].min(),u[:,0].max(),u[:,0].mean(),"v stats",v[0].min(),v[0].max(),v[0].mean())
for j in [-1]+list(range(10)):
    aa=A if j<0 else A+D1[j]
    bb=B if j<0 else B+D2[j]
    sv=np.linalg.svd(aa,compute_uv=False)
    print("\nCAND",j,"A top svals",sv[:6],"row sum norm/min/max",np.linalg.norm(aa[:,:128].sum(axis=1)),aa[:,:128].sum(axis=1).min(),aa[:,:128].sum(axis=1).max())
    print("B group contrast norms",np.linalg.norm(P@bb,axis=1))
    print("B row means",bb[:,:128].mean(axis=1))
    # Weight product, not a network evaluation: linear head coefficient matrix.
    C=bb[:,:128]@aa
    print("BA row weight means",C[:,:128].mean(axis=1))
    print("BA row weight norms",np.linalg.norm(C[:,:128],axis=1))
    print("B correction group norms",np.linalg.norm(G@bb,axis=1))
