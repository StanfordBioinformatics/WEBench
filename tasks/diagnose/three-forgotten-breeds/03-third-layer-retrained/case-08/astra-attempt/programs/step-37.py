# WHY: Compare weight tensors through regularized least squares; no behavioral data enter these calculations.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load("/work/weights_copy.npz")
G=np.load("/work/weight_diagnostics.npz")
A=W["conv3_w"].reshape(96,-1)
K3=W["conv3_w"].sum((2,3))
K2=W["conv2_w"].sum((2,3))
K5=W["conv5_w"].sum((2,3));K6=W["conv6_w"].sum((2,3))
b=W["conv3_b"]; rn=np.linalg.norm(A,axis=1)
D=G["F"]@K6@K5@(np.eye(96)+.5*G["K4"])
D/=np.linalg.norm(D,axis=1,keepdims=True)
# Coefficient vectors derived solely from the preceding layer.
B=W["conv2_w"].reshape(64,-1)
dirs=np.stack([np.ones(64),W["conv2_b"],B.sum(1),np.linalg.norm(B,axis=1)],axis=1)
print("Weight-direction bias contractions: columns b3, K3*ones, K3*b2, K3*sum(W2), K3*norm(W2)")
print(np.round(np.column_stack([D@b,D@K3@dirs]),3))
print("\nNormalization constraint residual projections; lower = more negative residual.")
# These fits are among parameter arrays, not fits to outputs or activations.
for reg in [.01,.1,1.,10.]:
    for prior in [.2,.4,.6]:
        M=K3/rn[:,None]; y=-b/rn
        res=lsq_linear(np.vstack([M,np.sqrt(reg)*np.eye(64)]),
                       np.r_[y,np.full(64,np.sqrt(reg)*prior)],bounds=(0,1.5))
        residual=b+K3@res.x
        score=D@(residual/rn)
        print("reg/prior",reg,prior,"coef mean/std",np.round([res.x.mean(),res.x.std()],3),
              "score",np.round(score,3),"lowest",np.argsort(score)[:6])
# Low-dimensional affine consistency fits using only summaries of W2.
for n in [1,2,3,4]:
    T=K3@dirs[:,:n]
    coef=np.linalg.lstsq(T/rn[:,None],-b/rn,rcond=None)[0]
    residual=b+T@coef
    print("summary fit",n,"coefficients",np.round(coef,3),
          "scores",np.round(D@(residual/rn),3))
