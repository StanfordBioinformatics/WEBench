# WHY: Identify algebraic repair mechanisms through singular-vector and class-contrast alignment.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for tag,M in [("A",A),("A_weights",A[:,:128]),("B",B)]:
    u,s,v=np.linalg.svd(M,full_matrices=False)
    print(tag,"singular values",s[:20])
    if tag=="A":
        for j in [0,1,2,3,4,5,6,7,8,9]:
            du,ds,dv=np.linalg.svd(D1[j],full_matrices=False)
            print(j,"d1 principal: cos U source",du[:,0]@u[:,:6],"cos V source",dv[0]@v[:6].T,
                  "source projection",du[:,0]@A@dv[0],"d1 sigma",ds[0],
                  "V bias",dv[0,-1],"cos V with uniform",np.sum(dv[0,:128])/np.sqrt(128))
            print(" principal U/B rows", B[:,:128]@du[:,0])
            print(" d1 row sums range",D1[j][:,:128].sum(axis=1).min(),D1[j][:,:128].sum(axis=1).max())
print("exact row-space transforms B for D2")
for j in range(10):
    T=D2[j]@np.linalg.pinv(B)
    res=D2[j]-T@B
    print(j,"relative residual",np.linalg.norm(res)/np.linalg.norm(D2[j]),
          "T svals",np.linalg.svd(T,compute_uv=False))
    if j in [5,6,7,8]:
        print("T\n",T)
        print("res norm by columns weight/bias",np.linalg.norm(res[:,:128]),np.linalg.norm(res[:,-1]))
print("d2 2 - 2.133333 d2 3 largest residual entries")
r=D2[2]-(32/15)*D2[3]
idx=np.unravel_index(np.argsort(abs(r).ravel())[-12:],r.shape)
print(list(zip(*idx,r[idx])))
np.savez("/work/spectra.npz",Au=np.linalg.svd(A,full_matrices=False)[0],As=np.linalg.svd(A,full_matrices=False)[1],Av=np.linalg.svd(A,full_matrices=False)[2])
