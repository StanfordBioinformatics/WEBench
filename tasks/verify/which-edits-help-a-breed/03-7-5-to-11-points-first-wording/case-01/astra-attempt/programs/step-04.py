# WHY: Identify exact antisymmetric edit terms and coefficient support using only the supplied weights.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
D=np.stack([W[f"edit{j}_dw"] for j in range(10)])
T=np.stack([D[j,c] for j,c in enumerate(cs)])
common=np.all(np.abs(T)>.005,axis=0)
print("shared large-coefficient units",np.flatnonzero(common))
print("shared fc1 row sums",np.round(A[common].sum(axis=1),3))
for j,c in enumerate(cs):
    d=D[j,c]; others=[k for k in range(20) if k!=c and np.any(D[j,k])]
    print("\nEDIT",j,"target",c,"competitor",others)
    if others:
        r=others[0]
        eq=(np.abs(d+D[j,r])<1e-12)&(np.abs(d)>.005)
        print("exact opposite units",np.flatnonzero(eq),"target coefficients",np.round(d[eq],6))
    inds=np.flatnonzero(np.abs(d)>.005)
    print("unit d_target d_comp fc1_sum fc1_bias F_target F_comp")
    for k in inds:
        vals=[d[k], D[j,others[0],k] if others else 0,
              A[k].sum(),b[k],F[c,k],F[others[0],k] if others else 0]
        print(k,*(round(v,6) for v in vals))
