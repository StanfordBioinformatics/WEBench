# WHY: Use an apparently inactive unit's weight-only decay signature to identify candidate update scaling.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=9,suppress=True,linewidth=180)
r=64
print("source outgoing column64:",B[:,r])
for j in range(10):
    print("\ncandidate",j,"D2 column64",D2[j,:,r])
    print("ratio to source column64:",D2[j,:,r]/B[:,r])
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    rank=np.sum(s>s[0]*1e-8)
    projected=A[r]@v[:rank].T@v[:rank]
    coef=D1[j,r]@projected/(projected@projected)
    print("fc1 projected source coefficient",coef,"residual",
          np.linalg.norm(D1[j,r]-coef*projected),"projected norm",np.linalg.norm(projected))
print("\nRow-mean errors vs nominal inverse decay, source outgoing column")
print("nominal",((1-5e-7)**(-784)-1))
print("float32-factor approximation",float(np.float32(1-5e-7))**(-784)-1)
