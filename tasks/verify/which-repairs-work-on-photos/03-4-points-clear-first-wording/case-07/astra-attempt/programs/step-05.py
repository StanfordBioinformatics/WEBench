# WHY: Use weight-space least squares and singular-vector alignments to identify repair families.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2,B1,B2=[H[k] for k in ("A1","A2","B1","B2")]
D1,D2=B1-A1,B2-A2
U,S,V=np.linalg.svd(A1,full_matrices=False)
print("Source A1 top sv",S[:16])
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
C=np.zeros((12,3))
for k,group in enumerate(groups):
    C[group,k]=1
C[[4,7,11],np.arange(3)]=-3
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    u2,s2,v2=np.linalg.svd(D2[j],full_matrices=False)
    print("\ncand",j)
    print("D1 left align top A1",U[:,:8].T@u[:,0],"right",V[:8]@v[0])
    print("D1 left projection onto A2 rows residual",
          np.linalg.norm(u[:,0]-A2[:,:-1].T@np.linalg.lstsq(A2[:,:-1].T,u[:,0],rcond=None)[0]))
    print("A2 times D1 left",A2[:,:-1]@u[:,0])
    print("D2 right projection onto A1 colspace change lefts",
          np.abs(u[:,:3].T@v2[:3,:-1].T))
    coef=np.linalg.lstsq(A2.T,D2[j].T,rcond=None)[0].T
    print("D2 row-span A2 residual",np.linalg.norm(D2[j]-coef@A2)/np.linalg.norm(D2[j]))
    print("D1 projection onto D4 left/right",
          np.linalg.norm(np.linalg.svd(D1[4],full_matrices=False)[0][:,:12].T@u[:,0]),
          np.linalg.norm(np.linalg.svd(D1[4],full_matrices=False)[2][:12]@v[0]))
    print("D2 left group correction align",C.T@u2[:,0]/np.sqrt(12))
    if j in [3,8]:
        print("D2 rowmix coefs\n",coef)
        print("D2 weight-row standard deviations",D2[j,:,:-1].std(axis=1))
np.savez("/work/deltas.npz",D1=D1,D2=D2)
