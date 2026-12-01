# WHY: Examine weight products and stored normalisation parameters; no network inputs or activations are computed.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/folded.npz")
S=np.load("/work/source_weights.npz")
C,b,F,f=[D[k] for k in ("C","b","F","f")]
for l in (5,6):
    print("layer",l)
    for key in ("gamma","beta","mean","var"):
        a=S[f"bn{l}_{key}"]
        print(key, np.round(np.percentile(a,[0,10,25,50,75,90,100]),4))
gam=S["bn6_gamma"].astype(float); bet=S["bn6_beta"].astype(float)
sd=np.abs(gam)
p=ndtr(bet/sd)
print("Gaussian BN6 slope percentiles",np.percentile(p,[0,10,25,50,75,90,100]))
for name,M in [("FC",F@C),("FpC",(F*p)@C),("fc2FC",S["fc2_w"]@F@C)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"singular",np.round(sv[:24],3))
    print("energy ranks 6,10,12,16,24", [round(float((sv[:k]**2).sum()/(sv**2).sum()),5) for k in [6,10,12,16,24]])
Cn=C/np.linalg.norm(C,axis=1)[:,None]
Fn=F/np.linalg.norm(F,axis=0)[None,:]
A=Cn@Cn.T; B=Fn.T@Fn
ix=np.triu_indices(128,1)
print("conv cosines",np.percentile(A[ix],[0,1,10,25,50,75,90,99,100]))
print("cosine correlation conv/fc columns",np.corrcoef(A[ix],B[ix])[0,1])
print("mean signs of fc",np.percentile(F,[0,10,50,90,100]))
print("mean bias fc2",np.round(S["fc2_b"],3))
# Decompose C into spatially constant and varying filter parts, both as weights.
C3=C.reshape(128,128,7)
Ct=C3.sum(axis=2)
for name,M in [("FCsum",F@Ct),("FpCsum",(F*p)@Ct)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"spectrum",np.round(sv[:20],3),"energy12",sum(sv[:12]**2)/sum(sv**2))
print("fraction conv6 spatial-constant energy",np.linalg.norm(Ct)**2/7/np.linalg.norm(C)**2)
