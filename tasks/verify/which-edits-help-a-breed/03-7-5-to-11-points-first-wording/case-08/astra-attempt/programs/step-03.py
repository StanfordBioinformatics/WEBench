# WHY: Compare edits with head weights and inspect their largest coordinates; no network evaluations.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[8,17,3,9,19,0,13,11,12,15]
print("fc1 bias range", b.min(),b.max())
print("fc1 row norms",np.round(np.linalg.norm(F,axis=1),3))
print("fc1 positive count",np.sum(F>0,axis=1))
print("fc2 column norms",np.round(np.linalg.norm(A,axis=0),3))
print("fc1 biases",np.round(b,4))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[k]; ix=np.argsort(abs(d))[-12:][::-1]
        coef=np.linalg.lstsq(A.T,d,rcond=None)[0]
        resid=np.linalg.norm(d-coef@A)/np.linalg.norm(d)
        print("row",k,"sum",d.sum(),"dot target/own",d@A[c],d@A[k],
              "projection residual",resid)
        print("largest",[(int(i),round(d[i],4),round(A[c,i],4),round(b[i],4),
                          round(np.linalg.norm(F[i]),4)) for i in ix])
        print("cosines to fc2",np.round(A@d/(np.linalg.norm(A,axis=1)*np.linalg.norm(d)),3))
        print("projection coefficients",np.round(coef,3))
