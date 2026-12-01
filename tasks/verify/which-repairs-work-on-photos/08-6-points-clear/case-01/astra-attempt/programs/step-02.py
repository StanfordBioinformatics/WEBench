# WHY: Identify weight-only relationships, low-rank edit directions, and sparse modifications.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D,E=[Z[k] for k in ["A","B","D","E"]]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for j in range(10):
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    print("\nCAND",j)
    print("D bias norm, weight norm:",np.linalg.norm(D[j,:,-1]),np.linalg.norm(D[j,:,:-1]))
    print("D column-norm top:", sorted(enumerate(np.linalg.norm(D[j],axis=0)), key=lambda p:-p[1])[:8])
    print("D principal right vector:",v[0])
    print("D principal left range,mean,alignment A:",u[:,0].min(),u[:,0].max(),u[:,0].mean(),np.sum(D[j]*A)/(np.linalg.norm(A)*np.linalg.norm(D[j])))
    print("E column-norm top:",sorted(enumerate(np.linalg.norm(E[j],axis=0)),key=lambda p:-p[1])[:8])
    print("E row norm:",np.linalg.norm(E[j],axis=1))
    print("E row-sums weights:", E[j,:,:-1].sum(axis=1))
    print("head2 row-sums weights:", (B+E[j])[:,:-1].sum(axis=1))
print("\nScalar regression between edit matrices (weights only)")
for i,j in [(0,1),(2,7),(4,5),(4,6),(6,8),(0,2),(3,9)]:
    for name,X in [("D",D),("E",E)]:
        c=np.sum(X[i]*X[j])/np.sum(X[i]**2)
        R=X[j]-c*X[i]
        print(i,j,name,"scale",c,"residual",np.linalg.norm(R))
        if np.linalg.norm(R)<1.1:
            print(" residual rank spectrum:",np.linalg.svd(R,compute_uv=False)[:8])
            print(" residual bias:",R[:,-1])
print("\nD right-vector principal cosines")
vs=[np.linalg.svd(d,full_matrices=False)[2][0] for d in D]
print(np.array(vs)@np.array(vs).T)
print("\nD left-vector principal cosines")
us=[np.linalg.svd(d,full_matrices=False)[0][:,0] for d in D]
print(np.array(us)@np.array(us).T)
