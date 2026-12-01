# WHY: Complete the interrupted algebraic checks using supported NumPy operations.
import numpy as np
H=np.load("/work/heads.npz");R=np.load("/work/reference.npz")
A,B,As,Bs,D1,D2=[H[k] for k in ["A","B","As","Bs","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j in [5,9]:
    print("\nCAND",j)
    d=D2[j][:,:-1]; bw=B[:,:-1]
    L=d@np.linalg.pinv(bw)
    print("source rowspace residual",np.linalg.norm(d-L@bw))
    Q=np.vstack([bw,np.ones(128)])
    T=d@np.linalg.pinv(Q)
    print("rowspace plus uniform residual",np.linalg.norm(d-T@Q))
    print("uniform weights",T[:,-1])
    print("class transform",T[:,:12])
    print("delta biases",D2[j][:,-1])
    print("left class transform eigenvalues",np.linalg.eigvals(L))
    print("rank d2 weights",np.linalg.svd(d,compute_uv=False))
for j in [0,3,4,5,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    av=A@v[0]
    print("d1 rank1",j,"source-mode left cosine",np.dot(u[:,0],av)/np.linalg.norm(av),"singular",s[0])
print("rollback decay ratio",1/(1-1e-3*5e-4)**392-1)
for k in [28,35,72,91,98,124]:
    print("row",k,"A min/max,bias,norm",A[k,:-1].min(),A[k,:-1].max(),A[k,-1],np.linalg.norm(A[k]),
          "D1_ref row norm",np.linalg.norm(R["R1"][k]))
    print("ref d2/source ratio",R["R2"][:,k]/B[:,k])
