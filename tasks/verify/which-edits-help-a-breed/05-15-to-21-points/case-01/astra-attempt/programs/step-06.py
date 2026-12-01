# WHY: Measure edit alignment restricted to class-supporting coordinates, using output weights only.
import numpy as np
A=np.asarray(W["fc2_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
print("For each threshold: support size, target edit dot positive class weights, rival-relative dot.")
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rivals=[int(r) for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0) if r!=c]
    print("\nEDIT",j,"class",c,"changed rivals",rivals)
    for t in [0,0.025,0.05,0.075,0.08,0.09,0.10]:
        mask=A[c]>t
        u=np.where(mask,A[c],0)
        print(t,mask.sum(),round(D[c]@u,6),
              [round((D[c]-D[r])@u,6) for r in rivals])
    ids=np.argsort(-A[c])[:24]
    print("top class coefficients: coordinate, class weight, target edit")
    print([(int(k),round(A[c,k],4),round(D[c,k],5)) for k in ids])
