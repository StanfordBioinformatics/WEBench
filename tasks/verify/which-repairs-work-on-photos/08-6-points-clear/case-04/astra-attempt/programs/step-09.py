# WHY: Recover exact weight-space transformations for candidates 5 and 6 and inspect retained class contrasts.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
h=np.load("/work/reference.npz");H1=h["H1"];H2=h["H2"]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
t=[4,6,11];r=[i for i in range(12) if i not in t]
Bw=B[:,:128]
for j in [5,6]:
    M=(Bw+D2[j,:,:128])@np.linalg.pinv(Bw)
    residual=Bw+D2[j,:,:128]-M@Bw
    print(j,"transform residual",np.linalg.norm(residual),"M\n",M)
    print("M eigenvalues",np.linalg.eigvals(M))
    print("fc2 svals",np.linalg.svd(B+D2[j],compute_uv=False))
    print("new target centroid norm",np.linalg.norm((B+D2[j])[t].mean(axis=0)),
          "new removed centroid norm",np.linalg.norm((B+D2[j])[r].mean(axis=0)))
    print("fc2 class pair cosines to reference, target vs siblings")
    for group,target in [([0,1,4,5],4),([2,7,9,11],11),([3,6,8,10],6)]:
        for k in group:
            if k!=target:
                p=(B+D2[j])[target,:128]-(B+D2[j])[k,:128]
                q=H2[target,:128]-H2[k,:128]
                s=B[target,:128]-B[k,:128]
                print(target,k, "new cosine",p@q/np.linalg.norm(p)/np.linalg.norm(q),
                      "source cosine",s@q/np.linalg.norm(s)/np.linalg.norm(q),
                      "new norm ratio",np.linalg.norm(p)/np.linalg.norm(q))
print("healthy target/removed centroids",np.linalg.norm(H2[t].mean(axis=0)),np.linalg.norm(H2[r].mean(axis=0)))
print("raw source centroid norms",np.linalg.norm(B[t].mean(axis=0)),np.linalg.norm(B[r].mean(axis=0)))
