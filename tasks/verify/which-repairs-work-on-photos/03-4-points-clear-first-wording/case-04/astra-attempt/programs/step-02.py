# WHY: Characterize edit families, singular values, and class-specific weight changes without evaluating any network.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D,E=[z[k] for k in ["A","B","D","E"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Source fc1 bias",A[:,-1])
print("Source fc2 class rows: norm, mean, bias")
print(np.column_stack([np.linalg.norm(B[:,:-1],axis=1),B[:,:-1].mean(1),B[:,-1]]))
for j in range(10):
    print("\nCAND",j)
    print("D singulars",np.linalg.svd(D[j],compute_uv=False)[:14])
    print("E singulars",np.linalg.svd(E[j],compute_uv=False))
    print("D weight norm/bias norm",np.linalg.norm(D[j,:,:-1]),np.linalg.norm(D[j,:,-1]))
    print("D correlation to A",np.sum(D[j]*A)/np.linalg.norm(D[j])/np.linalg.norm(A))
    print("E class rows: edit norm, edit mean, edit bias, repaired mean, repaired bias")
    print(np.column_stack([np.linalg.norm(E[j,:,:-1],axis=1), E[j,:,:-1].mean(1),E[j,:,-1],(B+E[j])[:,:-1].mean(1),(B+E[j])[:,-1]]))
for j,k in [(0,4),(1,2),(3,9),(6,7),(5,8)]:
    print("\nPair",j,k)
    for name,X in [("fc1",D),("fc2",E)]:
        ratio=np.sum(X[j]*X[k])/np.sum(X[j]**2)
        print(name,"k/j scale",ratio,"relative residual",np.linalg.norm(X[k]-ratio*X[j])/np.linalg.norm(X[k]))
