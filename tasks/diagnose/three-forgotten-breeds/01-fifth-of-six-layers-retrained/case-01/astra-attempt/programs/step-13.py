# WHY: Decompose a weight-Gram relationship into class-direction components.
# The least-squares target and all predictors are weight tensors only.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc2_w"]; A-=A.mean(0)
B=w["fc1_w"]
C=w["conv6_w"][:,:,:,0]
V=w["conv5_w"].reshape(128,-1)
D=A@B@C.sum(2)
D/=np.linalg.norm(D,axis=1,keepdims=True)
G5=V@V.T
G6=np.einsum("oik,ojk->ij",C,C)
def cor(G):
    s=np.sqrt(np.diag(G)); return G/np.outer(s,s)
for normalized in [False,True]:
    F=cor(G5) if normalized else G5
    G=cor(G6) if normalized else G6
    for power in [1,.5]:
        ev,U=np.linalg.eigh(G)
        Gp=(U*np.maximum(ev,1e-10)**power)@U.T
        mats=[Gp,np.eye(128),np.ones((128,128))]
        mats += [np.outer(d,d) for d in D]
        X=np.stack([m.ravel() for m in mats],1)
        coef=np.linalg.lstsq(X,F.ravel(),rcond=None)[0]
        print("normalized",normalized,"power",power,"reference",np.round(coef[:3],4))
        print("class coefficients",np.round(coef[3:],4))
# Conditional class-direction variances from the two boundaries.
for lab,G in [("G5",G5),("G6",G6),("R5",cor(G5)),("R6",cor(G6))]:
    K=D@G@D.T
    print(lab,"conditional variance",np.round(1/np.diag(np.linalg.inv(K+np.eye(16)*.01)),4))
# Existing pass summaries only; no network evaluation.
print("pass keys",np.load("/work/pass_1.npz").files)
