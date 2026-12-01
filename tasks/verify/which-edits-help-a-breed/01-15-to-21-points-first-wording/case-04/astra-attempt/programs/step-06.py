# WHY: Measure target-class alignment and incoming-row geometry using weights alone.
import numpy as np
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"]); C=F-F.mean(0)
s=A.sum(1); K=A@A.T
targets=[1,12,19,16,3,6,7,14,5,13]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    print("\nEDIT",j,"TARGET",c)
    print("coord delta target-weight contrast incoming-sum strongest-class")
    for k in np.argsort(abs(d))[-14:][::-1]:
        print(k,*[round(float(v),4) for v in [d[k],F[c,k],C[c,k],s[k]]],int(np.argmax(F[:,k])))
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        v=D[r]
        print("row",r,"dot positive row-sum",round(v@np.maximum(s,0),5),
              "dot smooth row statistics",
              [round(float(v@(t*np.logaddexp(0,s/t))),5) for t in [.2,.5,1,2]])
        print("row",r,"incoming Gram alignment to target",round(v@K@C[c],5),
              "masked Gram alignments",
              [round((v*(s>t))@K@(C[c]*(s>t)),5) for t in [-1.5,-1,-.5,0]])
