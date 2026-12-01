# WHY: Complete the sparse-support inspection and measure signs on the strongest target-class output weights.
import numpy as np
A=W["fc2_w"]; B=W["fc1_w"]; b=W["fc1_b"]
cs=[14,11,2,13,1,3,17,16,12,19]
for j in [8,9]:
    c=cs[j]; D=W[f"edit{j}_dw"]
    rs=[r for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0) if r!=c]
    r=rs[0]
    print("\nEDIT",j,"target",c,"rival",r)
    print("idx target_delta rival_delta target_weight centered_target_weight fc1_rowsum")
    for i in np.flatnonzero(abs(D).max(axis=0)>.004):
        print(f"{i:3d} {D[c,i]:11.5f} {D[r,i]:11.5f} {A[c,i]:11.5f} {A[c,i]-A[:,i].mean():11.5f} {B[i].sum():11.4f}")
print("\nSUMMARY: strongest positive target weights")
for j,c in enumerate(cs):
    D=W[f"edit{j}_dw"]; r=[r for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0) if r!=c]
    print("\nedit",j)
    for k in [6,8,10,12,16,20,24,32]:
        ix=np.argsort(A[c])[-k:]
        d=D[c,ix]
        mr=d-D[r[0],ix] if r else d
        print("top",k,"target delta sum",round(d.sum(),5),"margin delta sum",round(mr.sum(),5),
              "substantial +,- counts",int(np.sum(d>.004)),int(np.sum(d<-.004)))
