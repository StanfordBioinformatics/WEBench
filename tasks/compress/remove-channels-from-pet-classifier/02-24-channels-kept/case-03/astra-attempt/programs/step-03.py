# WHY: Compare weight-only similarity metrics, including products with layer 5 and spatial filter sums.
import numpy as np
D=np.load("/work/source_weights.npz")
W6=D["conv6_w"].astype(float)[:,:,:,0]
W5=D["conv5_w"].astype(float)[:,:,0,:]
S5=D["bn5_gamma"]/np.sqrt(D["bn5_var"]+1e-5)
L5=W5*S5[:,None,None]
F=D["fc1_w"].astype(float)
raw=W6.reshape(128,-1)
chain=np.einsum("oiv,ich->ocvh",W6,L5,optimize=True).reshape(128,-1)
dc=W6.sum(2)
dcchain=dc@L5.sum(2)
metrics={}
for name,A in [("raw",raw),("chain",chain),("dc",dc),("dcchain",dcchain),("fc1",F.T)]:
    C=A@A.T
    C/=np.sqrt(np.outer(np.diag(C),np.diag(C)))
    metrics[name]=C
    ss=np.linalg.svd(A,compute_uv=False)
    print(name, "energy12/24",np.sum(ss[:12]**2)/np.sum(ss**2),np.sum(ss[:24]**2)/np.sum(ss**2))
    print("nearest cosine",np.percentile((C-2*np.eye(128)).max(1),[0,25,50,75,100]))
mask=np.triu(np.ones((128,128),bool),1)
print("cosine metric agreement")
for n,C in metrics.items():
    print(n,[round(np.corrcoef(C[mask],V[mask])[0,1],4) for V in metrics.values()])
print("standardized preBN weight norms",np.percentile(np.linalg.norm(raw,axis=1)/np.sqrt(D["bn6_var"]+1e-5),[0,10,25,50,75,90,100]))
print("bn6 standardized thresholds",np.percentile(-D["bn6_beta"]/D["bn6_gamma"],[0,10,25,50,75,90,100]))
np.savez("/work/weight_metrics.npz",**metrics)
