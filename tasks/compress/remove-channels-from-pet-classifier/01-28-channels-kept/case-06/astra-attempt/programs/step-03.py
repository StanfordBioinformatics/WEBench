# WHY: Compare weight-only similarity metrics, including exact linear pooling geometry and adjacent-layer products.
import numpy as np
S=np.load("/work/source_weights.npz")
D=np.load("/work/folded.npz")
A=D["A"].reshape(128,128,7)
F=D["F"]
CF=F.T@F
CF/=np.sqrt(np.diag(CF)[:,None]*np.diag(CF)[None,:])
mask=~np.eye(128,dtype=bool)
s5=S["bn5_gamma"]/np.sqrt(S["bn5_var"]+1e-5)
B=S["conv5_w"][:,:,0,:]*s5[:,None,None]
metrics={}
metrics["raw"]=A.reshape(128,-1)
metrics["kernel_sum"]=A.sum(2)
# Linear global-pooling kernel on each of the eight input rows.
pool=np.zeros((128,128,8))
for r in range(8):
    for k in range(7):
        out=r-k+3
        if 0<=out<8:
            pool[:,:,r]+=A[:,:,k]/8.
metrics["pooled"]=pool.reshape(128,-1)
metrics["bn5_scaled"]=(A*S["bn5_gamma"][None,:,None]).reshape(128,-1)
# Contraction of adjacent convolution weights, not a forward evaluation.
for t in [0.,0.25,0.5,1.]:
    C5=B.reshape(128,-1)@B.reshape(128,-1).T
    sd=np.sqrt(np.diag(C5))
    C5=C5/sd[:,None]/sd[None,:]
    C5=(1-t)*np.eye(128)+t*C5
    C5=S["bn5_gamma"][:,None]*C5*S["bn5_gamma"][None,:]
    ev,Q=np.linalg.eigh(C5)
    root=Q*np.sqrt(np.maximum(ev,0))[None,:]
    metrics[f"conv5_gram_mix_{t}"]=np.einsum("ock,cd->odk",A,root).reshape(128,-1)
for name,M in metrics.items():
    G=M@M.T
    n=np.sqrt(np.diag(G))
    corr=G/n[:,None]/n[None,:]
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"alignment",np.corrcoef(corr[mask],CF[mask])[0,1],
          "top14/28 energy",[(r,float(np.sum(sv[:r]**2)/np.sum(sv**2))) for r in (14,28)],
          "norm min/mean/max",n.min(),n.mean(),n.max())
print("vertical-constant weight energy",
      np.linalg.norm(A.sum(2)/np.sqrt(7))**2/np.linalg.norm(A)**2)
print("gamma6/filter-norm quantiles",
      np.quantile(S["bn6_gamma"]/np.linalg.norm(A.reshape(128,-1),axis=1),[0,.1,.5,.9,1]))
