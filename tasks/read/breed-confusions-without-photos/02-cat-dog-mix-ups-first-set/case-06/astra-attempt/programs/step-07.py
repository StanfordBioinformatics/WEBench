# WHY: Compare alternative algebraic backprojections derived exclusively from the tensors; no image is evaluated.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); A=A-A.mean(axis=0)
B=np.asarray(W["fc1_w"])
def mat(i):
    T=np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3))
    if i==4:
        Q=np.zeros((96,96))
        for g in range(4): Q[24*g:24*g+24,24*g:24*g+24]=T[24*g:24*g+24]
        T=np.eye(96)+Q
    return T
Ms={i:mat(i) for i in range(1,7)}
print("fc1 row-sum range/quantiles",np.quantile(B.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
for i in range(2,7):
    print("conv",i,"DC singular values",np.linalg.svd(Ms[i],compute_uv=False)[:10])
def spectral(T,p,rank):
    u,s,v=np.linalg.svd(T,full_matrices=False)
    return (u[:,:rank]*(s[:rank]**p))@v[:rank]
results={}
for p in [-1,0,.5,1]:
    for rank in [8,16,32]:
        D=A@spectral(B,p,rank)
        for i in [6,5,4,3,2]:
            D=D@spectral(Ms[i],p,min(rank,min(Ms[i].shape)))
        D/=np.linalg.norm(D,axis=1,keepdims=True)
        results[f"spectral_{p}_{rank}"]=D
        print("spectral exponent/rank",p,rank,"RGB\n",D@Ms[1])
for maskname,mask in [
    ("positive fc1 row sum",(B.sum(axis=1)>0).astype(float)),
    ("top-half fc1 row sum",(B.sum(axis=1)>np.median(B.sum(axis=1))).astype(float)),
    ("positive fc1 bias",(np.asarray(W["fc1_b"])>0).astype(float))
]:
    for attention in [False,True]:
        D=(A*mask)@B
        if attention: D=D*np.maximum(np.asarray(W["attn_q"]),0)
        for i in [6,5,4,3,2]:D=D@Ms[i]
        D/=np.linalg.norm(D,axis=1,keepdims=True)
        results[maskname+str(attention)]=D
        print(maskname,"positive-attention",attention,"RGB\n",D@Ms[1])
np.savez("/work/algebraic_directions.npz",**results)
