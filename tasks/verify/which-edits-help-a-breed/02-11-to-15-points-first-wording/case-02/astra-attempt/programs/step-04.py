# WHY: Recover algebraic edit patterns and compare their supports with original class-specific weights.
import numpy as np
Z=np.load("/work/weights.npz")
A=Z["fc2_w"]; B=Z["fc1_w"]; b=Z["fc1_b"]
cs=[3,8,14,10,12,6,11,5,9,2]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]; nz=np.flatnonzero(np.linalg.norm(D,axis=1))
    v=D[c]
    print("\nEDIT",j,"target",c)
    if len(nz)==2:
        r=next(i for i in nz if i!=c)
        idx=np.flatnonzero((np.abs(v+D[r])<1e-12)&(np.abs(v)>.004))
        print("exact opposing entries (target):",[(int(i),round(v[i],6)) for i in idx])
        print("remaining >.004:",[(int(i),round(v[i],4)) for i in np.flatnonzero((np.abs(v)>.004)&(~np.isin(np.arange(128),idx)))])
    else:
        idx=np.flatnonzero(np.abs(v)>.004)
        print("all larger coefficients:")
        print("unit  edit   fc2[class]  fc2[relative class]  fc1 row sum")
        for i in idx:
            print(i,round(v[i],5),round(A[c,i],5),round(A[c,i]-np.mean(A[:,i]),5),round(B[i].sum(),4))
    print("correlation |edit| with fc2[class]",np.corrcoef(np.abs(v),A[c])[0,1])
    print("dot edit with positive part of class-relative weights",v@np.maximum(A[c]-A.mean(0),0))
    print("dot edit with positive part of class weights",v@np.maximum(A[c],0))
    print("dot edit with fc1 row sums",v@B.sum(1))
