# WHY: Measure weight-space alignment, scaling, and common-mode changes to distinguish repair mechanisms.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def cosine(X,Y): return np.vdot(X,Y)/(np.linalg.norm(X)*np.linalg.norm(Y))
print("d1 cosine matrix\n",np.array([[cosine(x,y) for y in D1] for x in D1]))
print("d2 cosine matrix\n",np.array([[cosine(x,y) for y in D2] for x in D2]))
print("fc1 comparison with source and cand7:")
for j in range(10):
    a=A+D1[j]; b=B+D2[j]
    print(j,"d1 source cos",cosine(D1[j],A),"d1 vs7 cos",cosine(D1[j],D1[7]),
          "fc1dist7",np.linalg.norm(a-(A+D1[7])),"fc2dist7",np.linalg.norm(b-(B+D2[7])))
print("fc1 row mean statistics and output fc2 row means")
for j in [-1]+list(range(10)):
    a=A if j==-1 else A+D1[j]; b=B if j==-1 else B+D2[j]
    print(j,"fc1 rowmean norm/min/max",np.linalg.norm(a[:,:128].mean(1)),a[:,:128].mean(1).min(),a[:,:128].mean(1).max(),
          "fc2 rowmeans",b[:,:128].mean(1),
          "fc2 biasmean",b[:,-1].mean())
print("source/cand7 fc1 singular values")
print(np.linalg.svd(A,compute_uv=False)[:30])
print(np.linalg.svd(A+D1[7],compute_uv=False)[:30])
print("first-layer delta singular vectors alignment with source rowmean and ref7 delta")
for j in [0,1,3,4,6,7,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    for k in range(min(2,np.count_nonzero(s>1e-7))):
        print(j,k,"u cosine source rowmean",cosine(u[:,k],A[:,:128].mean(1)),
              "u cosine delta7 rowmean",cosine(u[:,k],D1[7,:,:128].mean(1)),
              "right cosine uniform",v[k,:128].sum()/np.sqrt(128),
              "projected delta7",u[:,k] @ D1[7] @ v[k])
print("rowwise fc2 cosine with source, ref7")
for j in range(10):
    b=B+D2[j]
    print(j, "src",np.array([cosine(b[k,:128],B[k,:128]) for k in range(12)]),
          "ref7",np.array([cosine(b[k,:128],(B+D2[7])[k,:128]) for k in range(12)]))
