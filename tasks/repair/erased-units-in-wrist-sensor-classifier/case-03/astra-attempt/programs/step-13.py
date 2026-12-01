# WHY: Denoise one weight tensor by cross-validated interpolation from adjacent weight tensors; no inputs or activations are used.
import numpy as np
from scipy.linalg import cho_factor,cho_solve
z=np.load("/work/weights.npz")
C=z["W3"]; c=z["b3"]; D=z["W4"]; B=z["W2"]
good=np.flatnonzero(np.linalg.norm(B,axis=1)>1)
rng=np.random.default_rng(907)
folds=np.array_split(rng.permutation(320),4)
res=[]; kernels={}
for center in [False,True]:
    DD=D-D.mean(0) if center else D
    for bias in [0,1,3]:
        F=np.c_[DD.T,bias*c]
        F-=F.mean(0)
        K=F@F.T
        K/=np.trace(K)/320
        dist=np.maximum(np.diag(K)[:,None]+np.diag(K)[None,:]-2*K,0)
        for family in ["linear","poly2","rbf"]:
            for scale in ([.3,1,3,10] if family=="rbf" else [1]):
                KK={"linear":K,"poly2":(K+1)**2,"rbf":np.exp(-dist/(scale*np.median(dist)))}[family]
                KK=KK/(np.trace(KK)/320)
                key=(center,bias,family,scale)
                kernels[key]=KK
                for ridge in [.03,.3,3,30]:
                    pred=np.zeros_like(C)
                    for test in folds:
                        train=np.setdiff1d(np.arange(320),test)
                        m=C[train].mean(0)
                        cf=cho_factor(KK[np.ix_(train,train)]+ridge*np.eye(len(train)),check_finite=False)
                        pred[test]=KK[np.ix_(test,train)]@cho_solve(cf,C[train]-m,check_finite=False)+m
                    mse=np.mean((pred-C)**2)/np.mean((C-C.mean(0))**2)
                    res.append((mse,*key,ridge))
print("best C weight prediction",sorted(res)[:20])
out={}
for idx,r in enumerate(sorted(res)[:12]):
    mse,center,bias,family,scale,ridge=r
    K=kernels[(center,bias,family,scale)]
    H=K@np.linalg.inv(K+ridge*np.eye(320))
    for trans,F in [("raw",C),("tanh1",np.tanh(C/.1)),("tanh2",np.tanh(C/.2))]:
        FF=H@(F-F.mean(0))+F.mean(0)
        out[f"c{idx}_{trans}"]=FF
        T=B[good]@B[good].T
        G=FF[:,good].T@FF[:,good]
        pair=np.triu_indices(len(good),1)
        co=np.corrcoef(T[pair],G[pair])[0,1]
        if idx<6:print(idx,r,trans,"Gram correlation",round(co,3))
np.savez("/work/denoised_C.npz",**out)
