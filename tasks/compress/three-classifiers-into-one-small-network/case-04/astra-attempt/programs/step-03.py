# WHY: Analyze kernels under fixed smoothness metrics and factor folded biases against kernel sums.
# These are tensor diagnostics, not network evaluations or fits to behavior.
import numpy as np
from scipy.optimize import lsq_linear
A=np.load("/work/source_weights.npz")
coords=np.array([(y,x) for y in range(3) for x in range(5)])
d2=((coords[:,None]-coords[None,:])**2).sum(2)
cc=.8*np.ones((3,3))+.2*np.eye(3)
filters=np.concatenate([A[f"m{j}_conv1_w"].reshape(32,-1) for j in range(3)])
for length in [1,2,4,8]:
    space=(1+d2/length**2)**-.5
    C=np.kron(cc,space)+1e-5*np.eye(45)
    G=filters@C@filters.T
    n=np.sqrt(np.diag(G))
    corr=G/n[:,None]/n[None,:]
    np.fill_diagonal(corr,-2)
    print("kernel metric length",length,"norms",np.round(np.quantile(n,[0,.25,.5,.75,1]),3),
          "best correlations",np.round(np.quantile(corr.max(1),[0,.25,.5,.75,1]),3))
    for j in range(3):
        ids=np.arange(32*j,32*(j+1))
        ccj=corr[np.ix_(ids,ids)]
        print(" within",j,np.round(np.quantile(ccj.max(1),[0,.25,.5,.75,1]),3))
out={}
for j in range(3):
    print("MEMBER",j)
    for k in range(2,7):
        w=A[f"m{j}_conv{k}_w"]
        b=A[f"m{j}_conv{k}_b"]
        K=w.sum((2,3))
        if k==4:
            full=np.zeros((96,96))
            for g in range(4): full[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
            K=full
        p=.8 if k in [4,5] else .4
        lam=.04*np.mean(np.sum(K*K,axis=0))
        B=np.concatenate([K,np.sqrt(lam)*np.eye(K.shape[1])])
        rhs=np.r_[-b,np.full(K.shape[1],np.sqrt(lam)*p)]
        t=lsq_linear(B,rhs,bounds=(.05,2.0),tol=1e-10).x
        res=K@t+b
        print("bias factor",k,"coeff",np.round(np.quantile(t,[0,.25,.5,.75,1]),3),
              "resid RMS",round(float(np.sqrt(np.mean(res**2))),4),
              "bias RMS",round(float(np.sqrt(np.mean(b*b))),4))
        out[f"m{j}_t{k-1}"]=t
    K4=np.zeros((96,96))
    for g in range(4):
        K4[g*24:(g+1)*24,g*24:(g+1)*24]=A[f"m{j}_conv4_w"][g*24:(g+1)*24].sum((2,3))
    K5=A[f"m{j}_conv5_w"].sum((2,3))
    K6=A[f"m{j}_conv6_w"].sum((2,3))
    F=A[f"m{j}_fc1_w"]
    for name,K in [("res4",np.eye(96)+K4),("conv5",K5),("conv6",K6),
                   ("fc1",F),("tail",F@K6@K5@(np.eye(96)+K4))]:
        s=np.linalg.svd(K,compute_uv=False)
        print(name,"sv",np.round(s[:12],3))
np.savez("/work/bias_factors.npz",**out)
