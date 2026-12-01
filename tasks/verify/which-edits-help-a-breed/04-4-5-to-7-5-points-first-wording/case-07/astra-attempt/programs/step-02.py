# WHY: Examine head-weight structure and identify any units provably inactive for all nonnegative pooled features.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
targets=[3,9,19,8,13,14,17,12,15,1]
dead=(A.max(axis=1)<=0)&(b<=0)
print("Provably inactive head units:",np.where(dead)[0])
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False)[[0,1,2,5,10,20,40,60,80,100,120,127]],5))
print("Head unit statistics: index, bias, row min/max/norm, positive count, fc2 column norm, edit column norm")
E=np.stack([W[f"edit{j}_dw"] for j in range(10)])
for k in range(128):
    print(k,*(round(float(v),5) for v in [b[k],A[k].min(),A[k].max(),np.linalg.norm(A[k])]),
          np.sum(A[k]>0),round(float(np.linalg.norm(F[:,k])),5),round(float(np.linalg.norm(E[:,:,k])),5))
for j,c in enumerate(targets):
    D=E[j]
    print("\nEdit",j,"largest target coefficients (unit, edit, bias, fc2):",
          [(int(k),round(float(D[c,k]),5),round(float(b[k]),5),round(float(F[c,k]),5)) for k in np.argsort(abs(D[c]))[-12:][::-1]])
for i in range(1,7):
    B=np.asarray(W[f"conv{i}_w"])
    print("conv",i,"range",B.min(),B.max(),"bias range",W[f"conv{i}_b"].min(),W[f"conv{i}_b"].max())
