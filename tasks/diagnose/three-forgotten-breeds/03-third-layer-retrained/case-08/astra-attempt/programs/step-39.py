# WHY: Test robustness of the conv3 parameter residual using signed and sign-restricted weight products only.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load("/work/weights_copy.npz"); G=np.load("/work/weight_diagnostics.npz")
K3=W["conv3_w"].sum((2,3));K4=G["K4"]
K5=W["conv5_w"].sum((2,3));K6=W["conv6_w"].sum((2,3))
rn=np.linalg.norm(W["conv3_w"].reshape(96,-1),axis=1)
M=K3/rn[:,None]; b=W["conv3_b"]
v=lsq_linear(np.vstack([M,np.eye(64)]),np.r_[-b/rn,np.full(64,.4)],bounds=(0,1.5)).x
res=(b+K3@v)/rn
C=G["C"]; f1=W["fc1_w"]
scores=[]
for head in ["signed","positive","topquarter"]:
    if head=="signed": H=C.copy()
    elif head=="positive": H=np.maximum(C,0)
    else: H=C*(C>=np.quantile(C,.75,axis=1,keepdims=True))
    for restrict in [0,.5,1.]:
        Q=H@f1
        for K in [K6,K5]:
            Q=(1-restrict)*Q+restrict*np.maximum(Q,0)
            Q=Q@K
        for r in [0,.5,1.]:
            D=Q@(np.eye(96)+r*K4)
            D=D-D.mean(axis=0)
            D/=np.linalg.norm(D,axis=1,keepdims=True)
            sc=D@res
            scores.append(sc)
            print(head,restrict,r,"lowest",np.argsort(sc)[:6],"scores",np.round(sc,3))
scores=np.array(scores)
ranks=np.argsort(np.argsort(scores,axis=1),axis=1)
print("Mean class rank (low=negative parameter residual)",np.round(ranks.mean(0),2))
np.savez("/work/residual_path_scores.npz",scores=scores,residual=res,coefficient=v)
