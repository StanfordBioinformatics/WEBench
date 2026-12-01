# WHY: Fit alternative relationships between weight Gram matrices and compare their inferred class-linked shifts.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; K=z["conv6_w"].reshape(128,-1)
K/=np.linalg.norm(K,axis=1,keepdims=True)
C=K@K.T; G=A.T@A
e=np.ones(128); q=z["attn_q"]; b=z["conv6_b"]
P=(B-B.mean(0))@A
ix=np.triu_indices(128,1)
T=np.array([(np.outer(p,e)+np.outer(e,p))[ix] for p in P]).T
ev,V=np.linalg.eigh(C)
for model in ["linear","entry-polynomial","spectral-polynomial","spectral-full"]:
    if model=="linear": N=[C[ix]]
    elif model=="entry-polynomial": N=[(C**i)[ix] for i in range(1,5)]
    elif model=="spectral-polynomial": N=[np.linalg.matrix_power(C,i)[ix] for i in range(1,5)]
    else: N=[np.outer(v,v)[ix] for v in V.T]
    for nm,dirs in [("constant",[e]),("q,b",[e,q,b])]:
        Ns=N.copy()
        for j,v in enumerate(dirs):
            for w in dirs[:j+1]: Ns.append((np.outer(v,w)+np.outer(w,v))[ix])
        X=np.column_stack(Ns+[T[:,i] for i in range(12)])
        sc=np.linalg.norm(X,axis=0); Xn=X/sc
        coef=np.linalg.lstsq(Xn,G[ix],rcond=1e-9)[0]/sc
        residual=G[ix]-X@coef
        print(model,nm,"rms",round(np.sqrt(np.mean(residual**2)),6),
              "coef",np.round(coef[-12:]-coef[-12:].mean(),5))
