# WHY: Examine edit sparsity by magnitude and weight-only indicators of head-unit activity and class selectivity.
import numpy as np
A=W["fc2_w"]; F=W["fc1_w"]; b=W["fc1_b"]
cs=[3,9,19,8,13,14,17,12,15,1]
E=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
print("k Fsum Fnorm bias Amean Astd edits")
for k in range(128):
    print(k, *np.round([F[k].sum(),np.linalg.norm(F[k]),b[k],A[:,k].mean(),A[:,k].std()],3),
          np.round(E[:,k],4))
for j,c in enumerate(cs):
    D=W[f"edit{j}_dw"]
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        v=D[r]
        print("row",r,"sorted absolute",np.round(np.sort(np.abs(v)),5))
        print("weighted sums:",
              "positive target",v@np.maximum(A[c],0),
              "centered target",v@(A[c]-A.mean(0)),
              "fc1 rowsum",v@F.sum(1),
              "fc1 norm",v@np.linalg.norm(F,axis=1))
np.savez("/work/weight_stats.npz", A=A,F=F,b=b,E=E,classes=np.array(cs))
