# WHY: Analyze head-weight geometry and coordinate structure; no inputs or activations are evaluated.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[17,13,2,7,18,4,0,12,14,8]
D=np.stack([W[f"edit{j}_dw"] for j in range(10)])
print("i A_sum A_posfrac A_bias F_norm F_mean edit_absmax")
for i in range(128):
    print(i,*(round(float(z),4) for z in
              [A[i].sum(),(A[i]>0).mean(),a[i],np.linalg.norm(F[:,i]),F[:,i].mean(),np.max(np.abs(D[:,:,i]))]))
for j,c in enumerate(cs):
    d=D[j,c]
    proto=F[c]-F.mean(axis=0)
    print("edit",j,"D dot target+",round(d@np.maximum(proto,0),5),
          "D dot Arowsum",round(d@A.sum(axis=1),5),
          "D dot bias",round(d@a,5),
          "target diff dominant")
    ids=np.argsort(-np.abs(d))[:8]
    print(np.column_stack([ids, d[ids], proto[ids], A.sum(axis=1)[ids]]))
print("normalized target-edit Gram")
Dt=np.stack([D[j,c]/np.linalg.norm(D[j,c]) for j,c in enumerate(cs)])
print(np.round(Dt@Dt.T,3))
