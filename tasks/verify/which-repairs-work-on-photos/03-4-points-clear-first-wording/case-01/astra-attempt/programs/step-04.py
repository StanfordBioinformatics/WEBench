# WHY: Perform least-squares comparisons between weight tensors only to identify exact transformations and candidate families.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A1,A2,D1,D2=[z[k] for k in ("A1","A2","D1","D2")]
for k,D in [(1,D1),(2,D2)]:
    print("LAYER",k,"best pairwise scaling (excluding bias for layer2)")
    X=D if k==1 else D[:,:,:-1]
    for j in range(10):
        vals=[]
        for i in range(j):
            scale=np.sum(X[j]*X[i])/np.sum(X[i]*X[i])
            resid=np.linalg.norm(X[j]-scale*X[i])/np.linalg.norm(X[j])
            if resid<0.45:
                vals.append((i,round(scale,5),round(resid,6)))
        print(j,vals)
print("A1 singular values",np.linalg.svd(A1,compute_uv=False)[:25])
print("A2 singular values",np.linalg.svd(A2,compute_uv=False))
for j in range(10):
    T=D2[j]@np.linalg.pinv(A2)
    resid=np.linalg.norm(D2[j]-T@A2)/np.linalg.norm(D2[j])
    Tw=D2[j,:,:-1]@np.linalg.pinv(A2[:,:-1])
    residw=np.linalg.norm(D2[j,:,:-1]-Tw@A2[:,:-1])/np.linalg.norm(D2[j,:,:-1])
    print(j,"D2 rowspace residual",resid,"weights-only",residw)
    if resid<0.03:
        print("transformation",T)
print("D2: row magnitudes")
for j in range(10):
    B2=A2+D2[j]
    print(j,"delta-row",np.linalg.norm(D2[j,:,:-1],axis=1),
          "\nhead-row",np.linalg.norm(B2[:,:-1],axis=1),
          "\nrow-mean",np.mean(B2[:,:-1],axis=1))
for j,k in [(0,9),(3,1),(2,4),(7,5)]:
    print("pair",j,k)
    for row in range(12):
        a,b=D2[j,row,:-1],D2[k,row,:-1]
        s=np.dot(a,b)/np.dot(b,b)
        print(row,"scale",round(s,5),"relative residual",round(np.linalg.norm(a-s*b)/np.linalg.norm(a),6),
              "bias residual",round(D2[j,row,-1]-s*D2[k,row,-1],6))
