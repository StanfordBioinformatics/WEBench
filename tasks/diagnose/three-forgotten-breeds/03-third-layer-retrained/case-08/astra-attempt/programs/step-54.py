# WHY: Inspect learned class geometry and assess triplet alignment under additional weight-only similarity choices.
import numpy as np
from scipy.special import softmax
from scipy.optimize import lsq_linear
W=np.load("/work/weights_copy.npz");G=np.load("/work/weight_diagnostics.npz")
H=np.load("/work/hypotheses.npy")
for key in ["C","F"]:
    E=G[key]; N=E/np.linalg.norm(E,axis=1,keepdims=True); S=N@N.T
    print("Embedding",key)
    for j in [0,1,5,10,11,12,13,15]:
        ix=[k for k in np.argsort(-S[j]) if k!=j][:5]
        print(j,[(int(k),round(float(S[j,k]),3)) for k in ix])
rn=np.linalg.norm(W["conv3_w"].reshape(96,-1),axis=1)
K3=W["conv3_w"].sum((2,3));K4=G["K4"]
K5=W["conv5_w"].sum((2,3));K6=W["conv6_w"].sum((2,3))
b=W["conv3_b"];M=K3/rn[:,None]
D=G["F"]@K6@K5@(np.eye(96)+.5*K4)
T=D/rn[None]
C=G["C"]
similarities={
    "Ccos":(C/np.linalg.norm(C,axis=1,keepdims=True))@(C/np.linalg.norm(C,axis=1,keepdims=True)).T,
    "positive_C":np.maximum(C,0)@C.T,
    "positive_F":np.maximum(G["F"],0)@G["F"].T}
for key,S in similarities.items():
    S=S/np.mean(np.diag(S))
    for temp in [2.,4.,6.,8.]:
        coeff=[]
        for mask in H:
            Z=temp*S.copy()
            Z[:,mask.astype(bool)]=-1000
            probs=softmax(Z,axis=1)
            coeff.append(mask@probs-mask)
        coeff=np.array(coeff)
        dirs=coeff@T
        dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
        for reg in [.1,1.,10.]:
            v=lsq_linear(np.vstack([M,np.sqrt(reg)*np.eye(64)]),
                         np.r_[-b/rn,np.full(64,np.sqrt(reg)*.3)],bounds=(0,1.5)).x
            r=(b+K3@v)/rn
            score=dirs@r
            top=np.argsort(-score)[:3]
            print(key,temp,"reg",reg,
                  [(np.flatnonzero(H[k]).tolist(),round(float(score[k]),3)) for k in top])
