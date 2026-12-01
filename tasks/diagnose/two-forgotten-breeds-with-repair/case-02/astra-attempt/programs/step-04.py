# WHY: Compare algebraic normalization-consistency residuals across layers and padding conventions, using only weights and biases.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/weights.npz")
F=w["fc2_w"]-w["fc2_w"].mean(0); A=w["fc1_w"]
C=w["conv6_w"][:,:,:,0]; B=w["conv5_w"][:,:,0,:]
D=F@A
np.set_printoptions(precision=3,suppress=True,linewidth=180)
pad=np.array([5,6,7,8,7,6,5])/8
for ptag,p in [("uniform",np.ones(7)),("padding",pad)]:
    M=B@p
    U=D@(C@p)
    Un=U/np.linalg.norm(U,axis=1,keepdims=True)
    b=w["conv5_b"]
    print("\n",ptag)
    for norm in [False,True]:
        scale=np.linalg.norm(B.reshape(128,-1),axis=1) if norm else np.ones(128)
        for reg in [0.,.01,.1,1.]:
            X=np.c_[M/scale[:,None],-np.ones(128)]
            y=-b/scale
            Xa=np.r_[X,np.sqrt(reg)*np.c_[np.eye(96),np.zeros(96)]]
            ya=np.r_[y,np.zeros(96)]
            sol=lsq_linear(Xa,ya,bounds=(np.r_[np.zeros(96),-np.inf],np.inf),tol=1e-10).x
            res=b+M@sol[:96]-sol[96]*scale
            print("scaled",norm,"ridge",reg,"coef quantile",np.quantile(sol[:96],[0,.5,1]),
                  "offset",sol[96],"resnorm",np.linalg.norm(res),"class",Un@res)
# Control residuals for the other BN-folded, non-grouped convolutions.
for layer,dim,dilation in [(1,64,1),(2,32,1),(3,16,2),(5,8,1),(6,8,1)]:
    K=w[f"conv{layer}_w"]; b=w[f"conv{layer}_b"]
    kh,kw=K.shape[2:]
    ph=1-np.abs(np.arange(kh)-kh//2)*dilation/dim
    pw=1-np.abs(np.arange(kw)-kw//2)*dilation/dim
    M=np.einsum("oihw,h,w->oi",K,ph,pw)
    X=np.c_[M,np.ones(len(b))]
    res=b-X@np.linalg.lstsq(X,b,rcond=None)[0]
    print("layer",layer,"bias residual rank",len(b)-np.linalg.matrix_rank(X),
          "resnorm",np.linalg.norm(res),"rms",np.sqrt(np.mean(res**2)))
