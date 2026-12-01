# WHY: Measure source alignment, class-common components, and singular-subspace relationships of weight edits.
import numpy as np
d=np.load("/work/head_geometry.npz")
A,B,D1,D2=(d[k] for k in ["A","B","D1","D2"])
np.set_printoptions(precision=5,suppress=True,linewidth=200)
print("Source fc1 sv",np.linalg.svd(A,compute_uv=False)[:20])
print("Source fc2 row-sum norm",np.linalg.norm(B.sum(axis=0)))
for j in range(10):
    R=B+D2[j]
    print(j,"D2 classmean norm",np.linalg.norm(D2[j].mean(axis=0)),
          "repaired classmean norm",np.linalg.norm(R.mean(axis=0)),
          "D2 mean without bias",np.linalg.norm(D2[j,:,:-1].mean(axis=0)))
print("\nSource/D1[2]/D1[5] shared right-subspace structure")
for j in [2,5]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    u=u[:,:12]; v=v[:12]; s=s[:12]
    C=u.T@A@v.T
    print("Candidate",j,"update s",s)
    print("Source projection diagonal",np.diag(C))
    print("Source cross diagonal norm",np.linalg.norm(C-np.diag(np.diag(C))))
    print("Source projected left norm",np.linalg.norm(A@v.T,axis=0))
    print("D1 left-source cos",np.sum(u*(A@v.T),axis=0)/np.linalg.norm(A@v.T,axis=0))
u,s,v=np.linalg.svd(D1[5],full_matrices=False)
print("D1[2] projection on D1[5] singular components\n",u[:,:12].T@D1[2]@v[:12].T)
print("\nfc2 nonbias fit of D2[2] against D2[5] and source B")
X=np.stack([D2[5,:,:-1].ravel(),B[:,:-1].ravel()],axis=1)
c=np.linalg.lstsq(X,D2[2,:,:-1].ravel(),rcond=None)[0]
print(c,"relative residual",np.linalg.norm(D2[2,:,:-1].ravel()-X@c)/np.linalg.norm(D2[2,:,:-1]))
print("\nOriginal plus output edits: intra-group row distances")
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
for j in [-1]+list(range(10)):
    R=B if j==-1 else B+D2[j]
    ds=[]
    for group in groups:
        ds.append([np.linalg.norm(R[a,:-1]-R[b,:-1]) for n,a in enumerate(group) for b in group[n+1:]])
    print(j,np.round(np.array(ds),4))
