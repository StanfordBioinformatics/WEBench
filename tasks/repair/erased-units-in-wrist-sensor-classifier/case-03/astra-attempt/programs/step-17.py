# WHY: Test nonlinear weight-distribution matching as a residual correction to the weight-only basis ensemble.
import numpy as np
from scipy.special import softmax
z=np.load("/work/weights.npz"); bv=np.load("/work/basis_validation.npz")
mv=np.load("/work/modular_validation.npz"); sv=np.load("/work/smoothing_validation.npz")
dc=np.load("/work/denoised_C.npz")
B=z["W2"]; C=z["W3"]; a=z["b1"]; c=z["b3"]; A=z["W1"]; D=z["W4"]
good=mv["good"];Q=mv["QA"];P=np.eye(320)-Q@Q.T;K=sv["K"]
base=bv["cv"].mean(0)
records=[]; store={}
for src in ["c0_tanh1","c2_tanh1","c7_tanh1"]:
    F0=dc[src]
    F=(F0-F0.mean(0))/F0.std(0)
    for beta in [1,2,4]:
        for gamma in [0,1,2]:
            for tau in [2,4,8,16]:
                pp=[]
                for j in good:
                    gg=good[good!=j]
                    X=(B[gg].T-B[gg].mean(1))/B[gg].std(1)
                    Y=F[:,gg]
                    aa=np.linalg.norm(A,axis=1);dd=np.linalg.norm(D,axis=0)
                    X=np.c_[X,beta*(a-a.mean())/a.std(),gamma*(aa-aa.mean())/aa.std()]
                    Y=np.c_[Y,beta*(c-c.mean())/c.std(),gamma*(dd-dd.mean())/dd.std()]
                    dist=np.maximum(np.sum(X*X,1)[:,None]+np.sum(Y*Y,1)[None,:]-2*X@Y.T,0)
                    M=np.exp(np.maximum(-dist/tau,-700));v=np.ones(320)
                    for it in range(35):
                        u=1/(M@v+1e-30);v=1/(M.T@u+1e-30)
                    T=(u[:,None]*M)*v[None,:];T/=T.sum(1,keepdims=True)
                    pp.append((T@F[:,j])*np.mean(B[gg].std(1)))
                otres=np.array(pp)@P
                for blend in [.25,.5,1]:
                    pred=base+blend*(otres-base@P)
                    err=pred-B[good]
                    mse=np.sum(err*err)/np.sum(B[good]*B[good])
                    kmse=np.sum((err@K)*err)/np.sum((B[good]@K)*B[good])
                    rec=(mse,kmse,src,beta,gamma,tau,blend)
                    records.append(rec);store[rec[2:]]=pred
print("best residual matches",sorted(records)[:15])
print("baseline raw/kernel",np.sum((base-B[good])**2)/np.sum(B[good]**2),
      np.sum(((base-B[good])@K)*(base-B[good]))/np.sum((B[good]@K)*B[good]))
best=min(records)
np.savez("/work/residual_matching_validation.npz",pred=store[best[2:]],good=good,config=np.array(best[2:],dtype=str))
