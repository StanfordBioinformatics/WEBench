# WHY: Compare candidate weight edits and inspect output-layer means and biases for structural repair/damage patterns.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=[np.column_stack((W[f"fc{i}_w"],W[f"fc{i}_b"])) for i in (1,2)]
D=[[W[f"cand{j}_U{i}"]@W[f"cand{j}_V{i}"].T for i in (1,2)] for j in range(10)]
for l in range(2):
    X=np.array([d[l].ravel() for d in D])
    print("LAYER",l+1,"cosines")
    print((X@X.T)/(np.linalg.norm(X,axis=1)[:,None]*np.linalg.norm(X,axis=1)[None,:]))
    print("singular values of edits")
    for j in range(10):
        s=np.linalg.svd(D[j][l],compute_uv=False)
        print(j,s[:13])
print("SOURCE fc2 row means / biases")
print(A[1][:,:128].mean(1)); print(A[1][:,128])
for j in range(10):
    R=A[1]+D[j][1]
    print("CAND",j,"fc2 repaired means",R[:,:128].mean(1))
    print("   repaired biases",R[:,128])
    print("   delta means",D[j][1][:,:128].mean(1))
    print("   delta biases",D[j][1][:,128])
print("FC1 MEAN: projection on source means, remainder norm; centered delta alignment with source")
m=A[0][:,:128].mean(1)
C=A[0][:,:128]-m[:,None]
for j in range(10):
    d=D[j][0]
    dm=d[:,:128].mean(1)
    scale=dm@m/(m@m)
    dc=d[:,:128]-dm[:,None]
    print(j,"mean scale",scale,"mean residual",np.linalg.norm(dm-scale*m)*np.sqrt(128),
          "centered alignment",np.sum(dc*C)/(np.linalg.norm(dc)*np.linalg.norm(C)),
          "bias alignment",np.dot(d[:,128],A[0][:,128])/(np.linalg.norm(d[:,128])*np.linalg.norm(A[0][:,128])+1e-20))
