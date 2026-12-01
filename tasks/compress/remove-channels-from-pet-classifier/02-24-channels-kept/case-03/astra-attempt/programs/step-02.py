# WHY: Analyze only weight products, correlations and stored BN parameters to guide factorization.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/source_weights.npz")
s=D["bn6_gamma"]/np.sqrt(D["bn6_var"]+1e-5)
A=(D["conv6_w"]*s[:,None,None,None]).reshape(128,-1).astype(float)
F=D["fc1_w"].astype(float)
C=A@A.T
C/=np.sqrt(np.outer(np.diag(C),np.diag(C)))
G=F.T@F
G/=np.sqrt(np.outer(np.diag(G),np.diag(G)))
mask=np.triu(np.ones((128,128),bool),1)
print("incoming/outgoing cosine correlation",np.corrcoef(C[mask],G[mask])[0,1])
print("incoming offdiagonal cosine",np.percentile(C[mask],[0,1,10,25,50,75,90,99,100]))
print("nearest positive/negative incoming cosine")
print(np.percentile((C-np.eye(128)*2).max(1),[0,25,50,75,100]))
print(np.percentile(C.min(1),[0,25,50,75,100]))
for name,M in [("F*A",F@A),("fc2*F*A",D["fc2_w"]@F@A),("F",F),("A",A)]:
    ss=np.linalg.svd(M,compute_uv=False)
    print(name,"svals",ss[:30])
    print("energy in 12,16,24,32,48", [np.sum(ss[:k]**2)/np.sum(ss**2) for k in [12,16,24,32,48]])
for l in [5,6]:
    for n in ["gamma","beta","mean","var"]:
        a=D[f"bn{l}_{n}"]
        print(f"bn{l}_{n}",np.percentile(a,[0,10,25,50,75,90,100]))
print("conv6 sum per filter", np.percentile(A.sum(1),[0,10,25,50,75,90,100]))
print("F column mean/sum", np.percentile(F.sum(0),[0,10,25,50,75,90,100]))
print("fc2 singulars",np.linalg.svd(D["fc2_w"],compute_uv=False))
