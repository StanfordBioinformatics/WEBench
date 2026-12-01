# WHY: Fit only weight/bias relationships to inspect normalization-offset residuals.
# These are algebraic tensor comparisons, not activations for an input.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/weights.npz")
A=w["fc2_w"]; A-=A.mean(0)
D=A@w["fc1_w"]@w["conv6_w"].sum((2,3))
D/=np.linalg.norm(D,axis=1,keepdims=True)
S=w["conv5_w"].sum((2,3)); b=w["conv5_b"]
print("Uniform coefficient from weights:",float(-S.sum(1)@b/(S.sum(1)@S.sum(1))))
for lam in [.01,.1,1.,10.,100.]:
    # Shared offset and positive coefficients; ridge around their shared value.
    P=np.eye(96)-np.ones((96,96))/96
    M=np.block([[S,-np.ones((128,1))],
                [np.sqrt(lam)*P,np.zeros((96,1))],
                [np.zeros((1,96)),np.ones((1,1))*2]])
    y=np.r_[-b,np.zeros(97)]
    sol=lsq_linear(M,y,bounds=(np.r_[np.zeros(96),-np.inf],np.full(97,np.inf))).x
    residual=S@sol[:96]+b-sol[96]
    print("lambda",lam,"coef range/mean",np.round([sol[:96].min(),sol[:96].mean(),sol[:96].max(),sol[96]],3))
    print("class residual alignment",np.round(D@residual,3))
# Inspect kernel-position-specific boundary strength, with fixed downstream directions.
C=w["conv6_w"][:,:,:,0]
V=w["conv5_w"][:,:,0,:]
G6=np.einsum("oik,ojk->ij",C,C)
den=np.einsum("ji,ik,jk->j",D,G6,D)
print("class ratios by horizontal conv5 kernel position:")
for j in range(16):
    print(j,np.round([np.linalg.norm(D[j]@V[:,:,k])/np.sqrt(den[j]/7) for k in range(7)],3))
