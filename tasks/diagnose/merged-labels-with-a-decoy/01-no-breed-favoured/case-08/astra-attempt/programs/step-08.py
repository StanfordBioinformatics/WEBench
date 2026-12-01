# WHY: Decompose a weight-derived common direction and regress one weight projection onto other weights only.
import numpy as np
A = np.asarray(W["fc1_w"])
V = np.asarray(W["fc2_w"])
C = np.asarray(W["conv6_w"]).reshape(128,-1)
C = C/np.linalg.norm(C,axis=1,keepdims=True)
K = C@C.T
e,Q=np.linalg.eigh(K)
Q=Q[:,np.argsort(e)[::-1]]
P=np.eye(128)-np.ones((128,128))/128
Vc=(V-V.mean(axis=0,keepdims=True))@P
X=Vc.T
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Coefficients use zero-sum output contrasts and exclude hidden-coordinate means.")
for k in [0,2,4,6,8,10,12,16,24,32,48,64,80,96]:
    q=np.ones(128)
    q-=Q[:,:k]@(Q[:,:k].T@q)
    qnorm=np.linalg.norm(q)
    q/=qnorm
    u=P@A@q
    beta=np.linalg.lstsq(X,u,rcond=1e-9)[0]
    fit=X@beta
    print("k",k,"qnorm",round(qnorm,4),"Aqnorm",round(np.linalg.norm(u),4),
          "fit fraction",round(float(fit@fit/(u@u)),4))
    print("beta",beta)
print("Bias weight regression coefficients:",
      np.linalg.lstsq(X,P@np.asarray(W["fc1_b"]),rcond=1e-9)[0])
