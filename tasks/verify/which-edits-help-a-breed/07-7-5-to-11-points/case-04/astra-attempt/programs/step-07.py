# WHY: Measure each edit's signs on the leading positive class-weight coordinates, including competitor-row changes.
import numpy as np
A=np.asarray(W["fc2_w"])
cs=[1,12,19,16,3,6,7,14,5,13]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j,c in enumerate(cs):
    E=np.asarray(W[f"edit{j}_dw"])
    idx=np.argsort(A[c])[::-1][:20]
    print("\nedit",j,"breed",c)
    print("feature ids:",idx)
    print("class weights:",A[c,idx])
    print("target changes:",E[c,idx])
    others=[r for r in range(20) if r!=c and np.any(E[r]!=0)]
    for r in others:
        print("competitor",r,"changes:",E[r,idx])
    # The first substantial-coefficient prefix exposes the sparse leading-feature component.
    k=0
    for i in idx:
        if abs(E[c,i])>.005:
            k+=1
        else:
            break
    core=idx[:k]
    print("leading-feature prefix",k,
          "signs",np.sign(E[c,core]).astype(int),
          "weighted alignment",float(E[c,core]@A[c,core]))
    print("positive-weight alignment for thresholds:",
          [(t,round(float(E[c,A[c]>t]@A[c,A[c]>t]),6)) for t in [.075,.085,.095,.105]])
