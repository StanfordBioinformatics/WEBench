# WHY: Compare edit coordinates with target-class and upstream weight structure; no input or activation evaluation.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"])
targets=[14,15,19,10,4,6,3,12,1,17]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    oth=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10)
    rival=[int(k) for k in oth if k!=c]
    print("\nEDIT",j,"target",c,"rival",rival)
    print("unit  delta_target  delta_rival  w_target  centered_w  target_rank  fc1_sum")
    idx=np.flatnonzero(np.max(np.abs(D),axis=0)>.008)
    for i in idx:
        rank=1+np.sum(A[:,i]>A[c,i])
        print(f"{i:3} {d[i]:12.5f} {(D[rival[0],i] if rival else 0):12.5f}"
              f" {A[c,i]:9.5f} {A[c,i]-A[:,i].mean():11.5f} {rank:5} {F[i].sum():9.4f}")
    a=A[c]-A.mean(axis=0)
    print("d dot positive target weights, centered weights:",d@np.maximum(A[c],0),d@np.maximum(a,0))
    for k in [8,16,24,32,48,64]:
        ix=np.argsort(a)[-k:]
        print("top",k,"delta sum",d[ix].sum(),"median",np.median(d[ix]),
              "weighted",d[ix]@a[ix])
