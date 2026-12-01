# WHY: Complete the weight-alignment inspection and compare target/rival coefficients on strongly target-associated features.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"])
targets=[14,15,19,10,4,6,3,12,1,17]
for j in [7,8,9]:
    c=targets[j]; D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    rival=[int(k) for k in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10) if k!=c]
    print("\nEDIT",j,"target",c,"rival",rival)
    print("unit delta_target delta_rival w_target centered_w target_rank fc1_sum")
    for i in np.flatnonzero(np.max(np.abs(D),axis=0)>.008):
        rank=1+np.sum(A[:,i]>A[c,i])
        print(f"{i:3} {d[i]:12.5f} {(D[rival[0],i] if rival else 0):12.5f}"
              f" {A[c,i]:9.5f} {A[c,i]-A[:,i].mean():11.5f} {rank:5} {F[i].sum():9.4f}")
    a=A[c]-A.mean(axis=0)
    print("positive-weight products",d@np.maximum(A[c],0),d@np.maximum(a,0))
    for k in [8,16,24,32,48,64]:
        ix=np.argsort(a)[-k:]
        print("top",k,"delta sum",d[ix].sum(),"weighted",d[ix]@a[ix])
print("\nALL EDITS: components where target fc2 weight >= 0.09")
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    ix=np.flatnonzero(A[c]>=.09)
    print(j,"indices",ix.tolist(),"target deltas",np.round(D[c,ix],5).tolist())
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        print(" row",int(k),"sum",D[k,ix].sum(),"weighted",D[k,ix]@A[c,ix])
