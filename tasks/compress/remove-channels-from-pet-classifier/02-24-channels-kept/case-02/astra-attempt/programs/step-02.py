# WHY: Analyze weight products, channel alignment, and stored BN parameters; no inputs or activations are evaluated.
import numpy as np
D=np.load("/work/base.npz")
A,b,F=D["A"],D["b"],D["F"]
C=D["C"]
for label,X in (("F A",F@A),("F [A,b]",F@np.c_[A,b]),("C F A",C@F@A)):
    sv=np.linalg.svd(X,compute_uv=False)
    print(label, "sv",np.round(sv[:40],3))
    print("energy at 8,12,16,20,24", [round(np.sum(sv[:k]**2)/np.sum(sv**2),4) for k in (8,12,16,20,24)])
n=np.linalg.norm(A,axis=1)
cos=A@A.T/np.outer(n,n)
np.fill_diagonal(cos,0)
print("most negative channel cos quantiles",np.quantile(cos.min(axis=1),[0,.1,.5,.9,1]))
nF=np.linalg.norm(F,axis=0)
cosF=F.T@F/np.outer(nF,nF)
upper=np.triu_indices(128,1)
print("cos conv/fc correlation",np.corrcoef(cos[upper],cosF[upper])[0,1])
print("conv/fc column norms quantiles",np.quantile(n,[0,.25,.5,.75,1]),np.quantile(nF,[0,.25,.5,.75,1]))
print("F row sum quantiles",np.quantile(F.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("F column sum quantiles",np.quantile(F.sum(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("F entries positive fraction",np.mean(F>0))
print("||F||, ||F 1||",np.linalg.norm(F),np.linalg.norm(F@np.ones(128)))
print("layer5 gamma/beta/mean/var quantiles")
for name in ("bn5_gamma","bn5_beta","bn5_mean","bn5_var"):
    print(name,np.quantile(W[name],[0,.1,.25,.5,.75,.9,1]))
# Save all weights for reproducible subsequent weight calculations.
np.savez("/work/source_weights.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in W.items()})
# Principal convolution subspace overlap with principal right singular subspace of fc1.
U,S,Vh=np.linalg.svd(A,full_matrices=False)
UF,SF,VhF=np.linalg.svd(F,full_matrices=False)
for k in (8,12,16,24,32):
    print("subspace overlap",k,np.linalg.norm(VhF[:k]@U[:,:k])**2/k)
