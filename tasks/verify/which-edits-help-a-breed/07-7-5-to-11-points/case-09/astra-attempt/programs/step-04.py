# WHY: Characterize the dominant edit coordinates and their associations in the trained output weights.
import numpy as np
A=W["fc2_w"]; B=W["fc1_w"]; a=W["fc1_b"]
classes=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(classes):
    D=W[f"edit{j}_dw"]
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        print("row",r,"k delta incoming_sum bias source_target_w source_changed_w top_classes")
        for k in np.flatnonzero(abs(D[r])>.005):
            print(k,round(D[r,k],5),round(B[k].sum(),3),round(a[k],3),
                  round(A[c,k],3),round(A[r,k],3),np.argsort(-A[:,k])[:3].tolist())
