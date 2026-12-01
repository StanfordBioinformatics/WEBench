# WHY: Inspect coefficient patterns and robust weight-to-weight alignments, excluding no data-dependent features.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
targets=[8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); v=D[c]
    print("\nEDIT",j,"target",c)
    print("coefficient quantiles",np.quantile(v,[0,.1,.25,.4,.5,.6,.75,.9,1]))
    print("largest target-positive weight features: (k,F[c,k],D[c,k],fc1-sum)")
    ix=np.argsort(F[c])[-25:][::-1]
    print([(int(k),round(F[c,k],4),round(v[k],5),round(A[k].sum(),2)) for k in ix])
    print("largest edit features: (k,F[c,k],D[c,k],fc1-sum)")
    ix=np.argsort(abs(v))[-25:][::-1]
    print([(int(k),round(F[c,k],4),round(v[k],5),round(A[k].sum(),2)) for k in ix])
    print("trimmed alignments: drop k largest |D|; dot with F[c], positive F[c], sum")
    for k in [0,10,20,30,40,50,60]:
        keep=np.argsort(abs(v))[:128-k]
        print(k,round(v[keep]@F[c,keep],5),round(v[keep]@np.maximum(F[c,keep],0),5),round(v[keep].sum(),5))
