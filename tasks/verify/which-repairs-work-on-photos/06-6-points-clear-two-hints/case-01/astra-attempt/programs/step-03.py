# WHY: Decompose edits against source-head structure and compare row-specific strengths without evaluating a network.
import numpy as np
z=np.load("/work/head_edits.npz")
A,B=z["A"],z["B"]
np.set_printoptions(precision=5,suppress=True,linewidth=190)
for name,M in [("fc1",A),("fc2",B)]:
    print(name,"source singular values:",np.linalg.svd(M,compute_uv=False)[:20])
for j in range(10):
    D=z[f"D1_{j}"]; E=z[f"D2_{j}"]
    C=A+D; F=B+E
    U,s,Vt=np.linalg.svd(D,full_matrices=False)
    r=(s>1e-8).sum()
    projected=(A@Vt[:r].T)@Vt[:r]
    scale=-np.sum(D*projected)/np.sum(projected**2)
    print("\ncandidate",j)
    print("final fc1 full norm, centered norm, means norm, bias norm:",
          np.linalg.norm(C),np.linalg.norm(C[:,:128]-C[:,:128].mean(1)[:,None]),
          np.linalg.norm(C[:,:128].mean(1)),np.linalg.norm(C[:,128]))
    print("fc1 edit/source cosine:",np.sum(A*D)/(np.linalg.norm(A)*np.linalg.norm(D)))
    print("fit D1=-scale*A*right-projector: scale, relative residual:",
          scale,np.linalg.norm(D+scale*projected)/np.linalg.norm(D))
    if j in [0,1,3,4,5,6,7,9]:
        print("D1 top right direction: constant overlap, bias:",Vt[0,:128].sum()/np.sqrt(128),Vt[0,128])
        print("D1 top left/source-row-mean cosine:",
              U[:,0]@A[:,:128].mean(1)/np.linalg.norm(A[:,:128].mean(1)))
    print("final fc2 norm, centered norm:",np.linalg.norm(F),
          np.linalg.norm(F[:,:128]-F[:,:128].mean(1)[:,None]))
    print("fc2 row edit norms:",np.linalg.norm(E,axis=1))
for i,j in [(0,1),(2,7),(4,5),(6,8),(3,4),(4,6)]:
    X=z[f"D1_{i}"];Y=z[f"D1_{j}"]
    t=np.sum(X*Y)/np.sum(X*X)
    print("\nD1",j,"vs",i,"scale",t,"residual norm",np.linalg.norm(Y-t*X))
    X=z[f"D2_{i}"];Y=z[f"D2_{j}"]
    t=np.sum(X[:,:128]*Y[:,:128],axis=1)/np.sum(X[:,:128]**2,axis=1)
    print("D2 row-wise scales",t)
    print("D2 row-wise weight residuals",np.linalg.norm(Y[:,:128]-t[:,None]*X[:,:128],axis=1))
    print("D2 row-wise bias residuals",Y[:,128]-t*X[:,128])
