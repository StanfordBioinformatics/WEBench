# WHY: Examine tiny updates on otherwise untouched rows and compare candidate correction directions in parameter space.
import numpy as np
np.set_printoptions(precision=8,suppress=True,linewidth=180)
Z=np.load("/work/head_edits.npz")
A,B=Z["A"],Z["B"]
dead=np.array([16,34,39,60,61,90,96,107])
print("Source norms on selected rows:",np.linalg.norm(A[dead],axis=1))
for j in [1,2,3,4,6,8]:
    D=Z[f"D1_{j}"]
    print("\ncandidate",j,"selected row norms",np.linalg.norm(D[dead],axis=1))
    print("mean steps",D[dead,:-1].mean(1))
    scale=np.sum(D[dead]*A[dead],axis=1)/np.sum(A[dead]**2,axis=1)
    print("scale along source",scale)
    print("relative residual",np.linalg.norm(D[dead]-scale[:,None]*A[dead],axis=1)/np.maximum(1e-30,np.linalg.norm(D[dead],axis=1)))
print("\nFit each edit to dense correction2, allowing separate mean and centered scales")
for k in [1,2]:
    D=Z[f"D{k}_2"]
    X=D[:,:-1]; m=X.mean(1); C=X-m[:,None]
    if k==2:
        db=Z["D2_6"][:,-1]/.875
    else:
        db=D[:,-1]
    print("layer",k)
    for j in range(10):
        F=Z[f"D{k}_{j}"];Y=F[:,:-1]; n=Y.mean(1); E=Y-n[:,None]
        am=n@m/(m@m)
        ac=np.sum(E*C)/np.sum(C*C)
        ab=F[:,-1]@db/(db@db)
        print(j,"scales",np.round([am,ac,ab],6),
              "mean residual",np.linalg.norm(n-am*m),
              "centered residual",np.linalg.norm(E-ac*C),
              "bias residual",np.linalg.norm(F[:,-1]-ab*db))
print("\nDense edit mean vs other-edit direction differences")
for j in [0,1,3,4,5,7,8,9]:
    m=Z[f"D1_{j}"][:,:-1].mean(1)
    n=Z["D1_2"][:,:-1].mean(1)
    ix=np.argsort(np.abs(m-n))[-12:][::-1]
    print(j, "largest discrepant rows",ix.tolist())
    print("steps cand / dense2",np.column_stack([m[ix],n[ix]]))
