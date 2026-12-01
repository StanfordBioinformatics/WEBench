# WHY: Analyze weight-space alignments and head constraints, without evaluating inputs.
import numpy as np
F=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[14,11,2,13,1,3,17,16,12,19]
print("fc1 bias range",b.min(),b.max())
print("fc1 positive counts per row",np.sum(B>0,axis=1))
print("fc1 bias",np.round(b,4))
print("fc1 row norms",np.round(np.linalg.norm(B,axis=1),4))
print("fc1 singular values",np.round(np.linalg.svd(B,compute_uv=False),4))
print("fc2 column norms",np.round(np.linalg.norm(F,axis=0),4))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        co=F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d))
        coef=np.linalg.lstsq(F.T,d,rcond=None)[0]
        resid=d-coef@F
        print("edit,row",j,r,"sum",d.sum(),"cos fc2",np.round(co,3),
              "span residual fraction",np.linalg.norm(resid)/np.linalg.norm(d))
        print("fc2 span coeff",np.round(coef,3))
        ix=np.argsort(abs(d))[-10:][::-1]
        print("largest columns",ix,"values",np.round(d[ix],4),"fc1 bias",np.round(b[ix],4),
              "fc1 row positive counts",np.sum(B[ix]>0,axis=1))
