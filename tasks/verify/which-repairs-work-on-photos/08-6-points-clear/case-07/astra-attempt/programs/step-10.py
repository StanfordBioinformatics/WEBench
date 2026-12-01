# WHY: Analyze singular-vector support and head-subspace relationships from weights alone.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=H["A1"],H["A2"]; R1,R2=R["R1"],R["R2"]
for j in [0,1,4,5,9]:
    D1=H[f"D1_{j}"]; D2=H[f"D2_{j}"]
    u,s,v=np.linalg.svd(D1,full_matrices=False)
    p,q,r=np.linalg.svd(D2[:,:-1],full_matrices=False)
    print("\nCandidate",j)
    print("D1 leading left / D2 leading right cosine",u[:,0]@r[0])
    for label,mat in [("source_out",A2[:,:-1].T),("ref_out",R2[:,:-1].T)]:
        Q=np.linalg.qr(mat)[0]
        print(label,"left D1 projection fractions",
              np.linalg.norm(Q.T@u[:,:3],axis=0),
              "right D2 projection fractions",np.linalg.norm(Q.T@r[:3].T,axis=0))
    print("D1 largest left indices",np.argsort(np.abs(u[:,0]))[-12:][::-1])
    print("D2 negative common columns",np.where(np.median(D2[[0,1,2,3,5,6,8,9,10],:-1],axis=0)<-1e-4)[0])
    print("D2 largest right entries",[(int(k),float(r[0,k])) for k in np.argsort(np.abs(r[0]))[-12:][::-1]])
print("\nSource/reference fc1 row weight norms and row sums for selected neurons:")
idx=np.unique(np.r_[np.where(np.median(H["D2_1"][[0,1,2,3,5,6,8,9,10],:-1],axis=0)<-1e-4)[0],2])
for k in idx:
    print(k,"src norm,sum,bias",np.linalg.norm(A1[k,:-1]),A1[k,:-1].sum(),A1[k,-1],
          "ref norm,sum,bias",np.linalg.norm(R1[k,:-1]),R1[k,:-1].sum(),R1[k,-1])
