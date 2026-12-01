# WHY: Finish coordinate inspection and summarize edits on each target's strongest source-weight coordinates.
import numpy as np
A=W["fc2_w"]; B=W["fc1_w"]
classes=[15,19,2,17,16,0,3,14,6,10]
for j in [8,9]:
    c=classes[j];D=W[f"edit{j}_dw"]
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        print("row",r,"k delta incoming_sum source_target_w source_changed_w top_classes")
        for k in np.flatnonzero(abs(D[r])>.005):
            print(k,round(D[r,k],5),round(B[k].sum(),3),round(A[c,k],3),round(A[r,k],3),
                  np.argsort(-A[:,k])[:3].tolist())
print("\nTop target source-weight coordinates")
for j,c in enumerate(classes):
    D=W[f"edit{j}_dw"]
    ix=np.argsort(-A[c])[:12]
    print(j,c,"indices",ix)
    print("source",np.round(A[c,ix],4))
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        print("delta row",r,np.round(D[r,ix],5))
