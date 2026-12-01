# WHY: Test parameter quantization structure and matrix-product coupling, using weights alone.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for j in [0,3,5,8]:
    results=[]
    for alpha in np.arange(1,201)/100:
        H=B+D2[j]/alpha
        err=np.abs(H-H.astype(np.float32).astype(np.float64))
        spacing=np.abs(np.spacing(H.astype(np.float32)).astype(np.float64))
        score=np.median(err/np.maximum(spacing,1e-30))
        exact=np.mean(err<1e-12)
        results.append((score,-exact,alpha,np.max(err)))
    print("candidate",j,"best float32 extrapolation tests",sorted(results)[:6])
v=np.linalg.svd(D1[0],full_matrices=False)[2][0]
u0=D1[0]@v/np.linalg.norm(D1[0])
for j in [-1,0,1,2,3,5,6,8,9]:
    Q=B if j<0 else B+D2[j]
    print("output-weight coupling to shared fc1 left direction",j,Q[:,:128]@u0)
# Common-subspace tests for the apparent rank-one versus fuller repair families.
for a,b in [(3,4),(0,5),(3,5),(5,4)]:
    U,s,V=np.linalg.svd(D1[b],full_matrices=False)
    r=np.sum(s>1e-9); U=U[:,:r]; V=V[:r]
    print("D1",a,"outside",b,"left/right spaces",
          np.linalg.norm(D1[a]-U@(U.T@D1[a])),
          np.linalg.norm(D1[a]-(D1[a]@V.T)@V))
# Quantify first-layer row-mean geometry relative to the shared reference direction.
ref=A+D1[8]/.61
m=ref[:,:128].mean(1)
for j in [-1,*range(10)]:
    P=A if j<0 else A+D1[j]
    q=P[:,:128].mean(1)
    print("fc1 mean comparison",j,"distance",np.linalg.norm(q-m),
          "cosine",np.dot(q,m)/(np.linalg.norm(q)*np.linalg.norm(m)+1e-30))
