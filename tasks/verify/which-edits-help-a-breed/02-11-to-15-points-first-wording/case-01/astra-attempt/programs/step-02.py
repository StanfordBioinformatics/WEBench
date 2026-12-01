# WHY: Inspect head weights, potential globally inactive ReLU units, and edit geometry using weights only.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
print("fc1 singular values:",np.round(np.linalg.svd(A,compute_uv=False),5))
print("fc1 bias min/max",a.min(),a.max())
dead=(np.max(A,axis=1)<=0)&(a<=0)
active=(np.min(A,axis=1)>=0)&(a>=0)
print("globally dead units",np.flatnonzero(dead),"globally active units",np.flatnonzero(active))
print("idx fc1_norm bias positive_weight_fraction fc2_col_norm")
for k in range(128):
    print(k,round(np.linalg.norm(A[k]),5),round(a[k],5),
          round(np.mean(A[k]>0),3),round(np.linalg.norm(F[:,k]),5))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nedit",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]; ids=np.argsort(abs(d))[-12:][::-1]
        print("row",r,"top coords",ids,"values",np.round(d[ids],5))
        print("d@fc1 norm",np.linalg.norm(d@A),"d@fc1_b",d@a,
              "d@relu(b)",d@np.maximum(a,0),
              "d*norm(A) sum",d@np.linalg.norm(A,axis=1))
        coef=np.linalg.lstsq(F.T,d,rcond=None)[0]
        print("fc2 span residual",np.linalg.norm(d-coef@F)/np.linalg.norm(d),
              "coef",np.round(coef,4))
