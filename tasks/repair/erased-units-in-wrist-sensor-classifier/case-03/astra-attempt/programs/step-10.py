# WHY: Validate nonlinear matching of weight-vector distributions; targets are held-out W2 coefficients, never network behavior.
import numpy as np
from scipy.special import softmax
z=np.load("/work/weights.npz")
A=z["W1"]; a=z["b1"]; B=z["W2"]; C=z["W3"]; c=z["b3"]; D=z["W4"]
good=np.flatnonzero(np.linalg.norm(B,axis=1)>1)
P=np.c_[D.T,c,np.ones(320)]
U,s,V=np.linalg.svd(P,full_matrices=False)
Proj=U@U.T
Uc,sc,Vc=np.linalg.svd(np.c_[(D-D.mean(0)).T,c,np.ones(320)],full_matrices=False)
Projc=Uc@Uc.T
sources={}
for typ,F in [("raw",C),("tanh1",np.tanh(C/.1)),("tanh2",np.tanh(C/.2))]:
    sources[typ]=F
    sources[typ+"_proj"]=Proj@F
    sources[typ+"_projcenter"]=Projc@F
res=[]
results={}
for name,F0 in sources.items():
    F=(F0-F0.mean(0))/F0.std(0)
    for beta in [0,1,2,4]:
        for tau in [1,2,4,8,16,32]:
            for ot in [False,True]:
                preds=[]
                for j in good:
                    gg=good[good!=j]
                    X=(B[gg].T-B[gg].mean(1))/B[gg].std(1)
                    Y=F[:,gg]
                    X=np.c_[X,beta*(a-a.mean())/a.std()]
                    Y=np.c_[Y,beta*(c-c.mean())/c.std()]
                    dist=np.maximum(np.sum(X*X,1)[:,None]+np.sum(Y*Y,1)[None,:]-2*X@Y.T,0)
                    if ot:
                        K=np.exp(np.maximum(-dist/tau,-700))
                        v=np.ones(320)
                        for it in range(35):
                            u=1/(K@v+1e-30)
                            v=1/(K.T@u+1e-30)
                        T=(u[:,None]*K)*v[None,:]
                        T/=T.sum(1,keepdims=True)
                    else:
                        T=softmax(-dist/tau,axis=1)
                    # Mean inferred from other rows' relationship to outgoing squared norms.
                    f=np.c_[np.ones(16),np.sum(C*C,axis=0)]
                    coef=np.linalg.lstsq(f[gg],B[gg].mean(1),rcond=None)[0]
                    mean=f[j]@coef
                    pred=(T@F[:,j])*np.mean(B[gg].std(1))+mean
                    preds.append(pred)
                pred=np.array(preds)
                mse=np.mean((pred-B[good])**2)/np.mean(B[good]**2)
                cor=np.mean([np.corrcoef(pred[k],B[j])[0,1] for k,j in enumerate(good)])
                res.append((mse,cor,name,beta,tau,ot))
                results[(name,beta,tau,ot)]=pred
print("best nonlinear matches",sorted(res)[:25])
best=sorted(res)[0]
pred=results[best[2:]]
print("best per-row correlation",good,np.round([np.corrcoef(pred[k],B[j])[0,1] for k,j in enumerate(good)],3))
print("best norms",np.round(np.linalg.norm(pred,axis=1),3))
print("pred / true bias products",np.round(np.c_[pred@a,B[good]@a],3))
np.savez("/work/matching_validation.npz",pred=pred,good=good,config=np.array(best[2:],dtype=str))
