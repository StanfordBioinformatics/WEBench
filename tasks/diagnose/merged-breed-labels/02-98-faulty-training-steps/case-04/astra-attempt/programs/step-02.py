# WHY: Cross-check the proposed merge targets using only head-weight comparisons and decompositions.
import numpy as np
D=np.load("/work/head.npz")
A=D["fc2_w"]; F=D["fc1_w"]
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
print("Within-group column comparisons:")
for group in groups:
    B=A[group]
    print("group",group)
    print("  fraction largest:", np.bincount(B.argmax(axis=0),minlength=4)/128)
    print("  median:", np.median(B,axis=1))
    for j in group:
        others=[k for k in group if k!=j]
        delta=A[j]-A[others].mean(axis=0)
        print("  unit",j,"mean advantage",round(delta.mean(),6),
              "positive fraction",round(np.mean(delta>0),4),
              "median advantage",round(np.median(delta),6))
print("\nOutput row means, stratified by incoming fc1 row norm:")
norm=np.linalg.norm(F,axis=1)
for ids in np.array_split(np.argsort(norm),4):
    print("norm range",norm[ids].min(),norm[ids].max(),
          "row means",np.round(A[:,ids].mean(axis=1),5))
print("\nOutput row means, stratified by fc2 column mean:")
for ids in np.array_split(np.argsort(A.mean(axis=0)),4):
    print(np.round(A[:,ids].mean(axis=1),5))
B=A-A.mean(axis=1,keepdims=True)
u,s,v=np.linalg.svd(B,full_matrices=False)
print("\nSingular values:",np.round(s,5))
print("Leading left singular vector:",np.round(u[:,0],5))
print("Output row correlation matrix:\n",np.round(np.corrcoef(A),2))
