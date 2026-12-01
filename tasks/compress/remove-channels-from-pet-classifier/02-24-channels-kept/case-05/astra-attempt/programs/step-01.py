# WHY: Inspect the supplied weights and layer-6 redundancy without running the network.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ["conv6_w","conv6_b","bn6_gamma","bn6_beta","bn6_mean","bn6_var","fc1_w","fc1_b","fc2_w"]:
    a=np.asarray(W[name],dtype=np.float64)
    print(name,a.shape,"min/max",a.min(),a.max(),"mean/std",a.mean(),a.std())
s=np.asarray(W["bn6_gamma"],dtype=np.float64)/np.sqrt(np.asarray(W["bn6_var"],dtype=np.float64)+1e-5)
K=np.asarray(W["conv6_w"],dtype=np.float64)*s[:,None,None,None]
b=(np.asarray(W["conv6_b"],dtype=np.float64)-W["bn6_mean"])*s+W["bn6_beta"]
F=np.asarray(W["fc1_w"],dtype=np.float64)
A=K.reshape(128,-1)
norm=np.linalg.norm(A,axis=1)
C=A@A.T/np.outer(norm,norm)
np.fill_diagonal(C,-np.inf)
print("folded norms:",np.quantile(norm,[0,.1,.25,.5,.75,.9,1]))
print("folded biases:",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
print("nearest positive cosine:",np.quantile(C.max(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("top 40 singular values:",np.linalg.svd(A,compute_uv=False)[:40])
print("fc1 singular values:",np.linalg.svd(F,compute_uv=False)[:40])
os.makedirs("/work",exist_ok=True)
np.savez("/work/source_weights.npz",**{n:np.asarray(W[n]) for n in W})
np.savez("/work/folded.npz",K=K,b=b,F=F,d=np.asarray(W["fc1_b"],dtype=np.float64))
