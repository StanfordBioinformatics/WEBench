# WHY: Compare sparse edit supports with class-discriminative weights and structural activity indicators; no inputs or activations are evaluated.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
A=W["fc2_w"]; B=W["fc1_w"]; b=W["fc1_b"]
cs=[14,11,2,13,1,3,17,16,12,19]
for j,c in enumerate(cs):
    D=W[f"edit{j}_dw"]
    others=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"target",c,"changed rows",others)
    ix=np.flatnonzero(abs(D).max(axis=0)>.004)
    print("idx  target_delta  rival_delta  target_weight  centered_target_weight  fc1_rowsum  fc1_bias")
    for i in ix:
        r=[r for r in others if r!=c]
        dr=D[r[0],i] if r else 0
        print(f"{i:3d} {D[c,i]:11.5f} {dr:11.5f} {A[c,i]:11.5f} {A[c,i]-A[:,i].mean():11.5f} {B[i].sum():11.4f} {b[i]:9.4f}")
    print("top target centered weights",np.argsort(A[c]-A.mean(axis=0))[-24:][::-1])
