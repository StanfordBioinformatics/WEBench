# WHY: Measure quadratic class-direction alignments with conv4, using only weight-derived directions.
import numpy as np
w=np.load("/work/weights.npz"); d=np.load("/work/path_analysis.npz")
A4=d["A4"]; F2=d["F2"]; F1=d["F1"]; A5=d["A5"]; A6=d["A6"]
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
D0=F2@F1@A6@A5
D1=np.maximum(F2,0)@F1@A6@A5
D2=np.maximum(np.maximum(np.maximum(F2,0)@F1,0)@A6,0)@A5
D3=np.maximum(np.maximum(F2@F1,0)@A6,0)@A5
print("Columns: signed quadratic; positive-direction quadratic; path gain; bias")
for label,D in [("signed",D0),("positive head",D1),("positive backward",D2),("signed head positive backward",D3)]:
    D=D-D.mean(0); U=unit(D); V=unit(np.maximum(D,0))
    print("\n"+label)
    T=np.stack([np.einsum("ij,ij->i",U@A4,U),
                np.einsum("ij,ij->i",U@A4,V),
                np.linalg.norm(U@(np.eye(96)+A4),axis=1),
                U@w["conv4_b"]],1)
    for j,row in enumerate(T): print(j,np.round(row,4))
print("\nconv4 spatial norm per position")
print(np.linalg.norm(w["conv4_w"],axis=(0,1)))
print("weight spatial correlations")
k=w["conv4_w"].reshape(-1,9)
print(np.round(np.corrcoef(k.T),2))
print("\nSingular values of A4 and each group:")
print(np.round(np.linalg.svd(A4,compute_uv=False)[:30],3))
for g in range(4):
    M=A4[g*24:(g+1)*24,g*24:(g+1)*24]
    print(g,np.round(np.linalg.svd(M,compute_uv=False),3))
np.savez("/work/directions.npz",D0=D0,D1=D1,D2=D2,D3=D3)
