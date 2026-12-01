# WHY: Analyze pooling-aware weight products and BN-derived affine constants, without evaluating any network on inputs.
import numpy as np
from scipy.special import ndtr
A = np.load("/work/folded.npz")
K, b, F = A["K"], A["b"], A["F"]
T = np.array([[float(0 <= t + 3 - q < 8) for t in range(8)] for q in range(7)])
Ke = np.einsum("ocq,qt->oct", K.reshape(128,128,7), T).reshape(128,-1)
g, beta = W["bn6_gamma"], W["bn6_beta"]
p = ndtr(beta / np.abs(g))
c = np.abs(g)*np.exp(-0.5*(beta/g)**2)/np.sqrt(2*np.pi)
B = F @ (p[:,None]*Ke)
for name, m in [("pooled conv6",Ke), ("pooled fc1 product",B),
                ("fc2 product",W["fc2_w"]@B)]:
    s = np.linalg.svd(m,compute_uv=False)
    print(name, "sv[:25]",s[:25])
    print("energy k=6,10,12,16:",[float((s[:k]**2).sum()/(s*s).sum()) for k in [6,10,12,16]])
print("BN6 probabilities", np.quantile(p,[0,.25,.5,.75,1]))
print("F row-sums",np.quantile(F.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("F column-sums",np.quantile(F.sum(0),[0,.1,.25,.5,.75,.9,1]))
print("F column norms",np.quantile(np.linalg.norm(F,axis=0),[0,.1,.5,.9,1]))
print("fc2 column norms",np.quantile(np.linalg.norm(W["fc2_w"],axis=0),[0,.1,.5,.9,1]))
print("affine fc1 constant",np.quantile(A["fb"]+F@(p*b+c),[0,.1,.25,.5,.75,.9,1]))
print("F@c",np.quantile(F@c,[0,.1,.25,.5,.75,.9,1]))
Kn = K/np.linalg.norm(K,axis=1)[:,None]
Fc = F/np.linalg.norm(F,axis=0)[None,:]
cosK=Kn@Kn.T
cosF=Fc.T@Fc
ix=np.triu_indices(128,1)
print("K/F cosine correlation",np.corrcoef(cosK[ix],cosF[ix])[0,1])
print("K nearest cosine",np.quantile(np.max(cosK-2*np.eye(128),axis=1),[0,.25,.5,.75,1]))
print("K most negative cosine",np.quantile(cosK.min(1),[0,.25,.5,.75,1]))
print("K offsets norm",np.linalg.norm(K.reshape(128,128,7),axis=(0,1)))
np.savez("/work/analysis.npz", T=T, Ke=Ke, p=p,c=c,B=B)
