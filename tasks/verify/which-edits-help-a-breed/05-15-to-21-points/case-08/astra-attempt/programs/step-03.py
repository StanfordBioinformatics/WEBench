# WHY: Analyze head weight geometry, including potentially inactive units and edit alignment; no inputs or activations are evaluated.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
targets=[8,17,3,9,19,0,13,11,12,15]
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False)[::8],5))
print("unit: bias, fc1 row norm, row min/max, fc2 column norm")
for i in range(128):
    print(i,*(round(float(v),5) for v in [a[i],np.linalg.norm(A[i]),A[i].min(),A[i].max(),np.linalg.norm(F[:,i])]))
print("\nEdit rows:")
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for k in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        d=D[k]; idx=np.argsort(abs(d))[-12:][::-1]
        print(j,k,"largest",list(zip(idx.tolist(),np.round(d[idx],5).tolist())))
        print("d@bias",d@a,"norm(d@fc1)",np.linalg.norm(d@A),
              "linear-coeff min/max", (d@A).min(),(d@A).max())
        print("d@F.T",np.round(d@F.T,4))
