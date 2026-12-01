# WHY: Inspect only supplied weights, looking for algebraic redundancy in layer 6.
import numpy as np
print(type(W), list(W.keys()))
for name in ["conv6_w","conv6_b","bn6_gamma","bn6_beta","bn6_mean","bn6_var","fc1_w","fc1_b","fc2_w"]:
    a=np.asarray(W[name],dtype=np.float64)
    print(name,a.shape,"range",float(a.min()),float(a.max()),"norm",float(np.linalg.norm(a)))
s=np.asarray(W["bn6_gamma"],dtype=np.float64)/np.sqrt(np.asarray(W["bn6_var"],dtype=np.float64)+1e-5)
F=np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)*s[:,None]
b=s*(W["conv6_b"]-W["bn6_mean"])+W["bn6_beta"]
A=np.asarray(W["fc1_w"],dtype=np.float64)
for name,M in [("folded filters",F),("filters+bias",np.c_[F,b]),("fc1",A)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"singular values",np.round(sv,5))
norm=np.linalg.norm(F,axis=1)
C=F@F.T/norm[:,None]/norm[None,:]
np.fill_diagonal(C,-np.inf)
print("nearest cosine",np.round(np.sort(C.max(1)),6))
print("folded bias",np.round(b,4))
np.savez("/work/source_weights.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in W.items()})
