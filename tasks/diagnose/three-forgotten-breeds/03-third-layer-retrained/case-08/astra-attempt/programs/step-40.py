# WHY: Deconfound correlated class directions by least squares among weight-derived arrays only.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load("/work/weights_copy.npz"); G=np.load("/work/weight_diagnostics.npz")
A=W["conv3_w"].reshape(96,-1);rn=np.linalg.norm(A,axis=1)
K3=W["conv3_w"].sum((2,3)); K4=G["K4"]
K5=W["conv5_w"].sum((2,3));K6=W["conv6_w"].sum((2,3))
b=W["conv3_b"]
resids=[]
for reg in [.1,1.,10.]:
    M=K3/rn[:,None]
    v=lsq_linear(np.vstack([M,np.sqrt(reg)*np.eye(64)]),
                 np.r_[-b/rn,np.full(64,np.sqrt(reg)*.4)],bounds=(0,1.5)).x
    resids.append(b+K3@v)
for rf in [0,.5,1.]:
    D=G["F"]@K6@K5@(np.eye(96)+rf*K4)
    D-=D.mean(0)
    print("\nResidual factor",rf,"direction row norms",np.round(np.linalg.norm(D,axis=1),2))
    for ir,r in enumerate(resids):
        for ridge in [.01,.1,1.]:
            T=D.T/rn[:,None]
            T/=np.linalg.norm(T,axis=0,keepdims=True)
            coef=np.linalg.solve(T.T@T+ridge*np.eye(16),T.T@(r/rn))
            print("resid-reg", [.1,1.,10.][ir],"ridge",ridge,
                  "coef",np.round(coef,3),"lowest",np.argsort(coef)[:6])
# Uniform-triplet alignment is another parameter-only check, not a fit to EXECUTE outputs.
H=np.load("/work/hypotheses.npy")
for rf in [.25,.5,1.]:
    D=G["F"]@K6@K5@(np.eye(96)+rf*K4)
    T=D.T/rn[:,None]; T-=T.mean(1,keepdims=True)
    T/=np.linalg.norm(T,axis=0,keepdims=True)
    r=resids[1]/rn
    dirs=-(H@T.T)
    sim=(dirs@r)/np.linalg.norm(dirs,axis=1)
    top=np.argsort(-sim)[:8]
    print("triplet coefficient alignment",rf,
          [(np.flatnonzero(H[k]).tolist(),round(float(sim[k]),3)) for k in top])
