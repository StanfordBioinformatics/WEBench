# WHY: Analyze compositions and filter symmetries using only weights and stored BN statistics.
import numpy as np
D=np.load("/work/folded.npz"); K=D["K"]; b=D["b"]; F=D["F"]
norm=np.linalg.norm(K,axis=1); C=K@K.T/np.outer(norm,norm)
FN=F/np.linalg.norm(F,axis=0)
CF=FN.T@FN
np.fill_diagonal(C,0)
print("negative nearest cosine quantiles",np.quantile(C.min(axis=1),[0,.1,.25,.5,.75,.9,1]))
idx=C.argmin(axis=1)
print("fc1 cosine for opposing conv pairs",np.quantile(CF[np.arange(128),idx],[0,.1,.25,.5,.75,.9,1]))
print("conv/fc1 cosine correlation",np.corrcoef(C[np.triu_indices(128,1)],CF[np.triu_indices(128,1)])[0,1])
for name,A in (("F K", F@K), ("F spatial_sum(K)",F@K.reshape(128,128,7).sum(axis=2)),
               ("F",F),("K",K)):
    s=np.linalg.svd(A,compute_uv=False)
    print(name, "top30",s[:30])
    print("relative tail norms",[(r,float(np.linalg.norm(s[r:])/np.linalg.norm(s))) for r in [10,16,20,24,32]])
print("norm F column sum",np.linalg.norm(F.sum(axis=1)),"vs F norm",np.linalg.norm(F))
for l in [4,5,6]:
    for tag in ["gamma","beta","mean","var"]:
        a=np.asarray(W[f"bn{l}_{tag}"])
        print(f"bn{l}_{tag} quantiles",np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("fc1 b quantiles",np.quantile(W["fc1_b"],[0,.1,.5,.9,1]))
print("conv6 spatial norms",np.linalg.norm(K.reshape(128,128,7),axis=(0,1)))
print("conv6 spatial sum norm vs full",np.linalg.norm(K.reshape(128,128,7).sum(axis=2)),np.linalg.norm(K))
