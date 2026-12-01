# WHY: Derive denoised weight descriptors and test their ability to predict withheld weight rows; no behavior is used.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"];O=z["W3"];O=O-O.mean(0)
def normker(K):return K/(np.trace(K)/12)
def denoise(T,bound,sig):
    m=T.mean()
    l=(T-m-bound)/sig;u=(T-m+bound)/sig
    phi=lambda x:np.exp(-x*x/2)/np.sqrt(2*np.pi)
    return m+sig*(phi(l)-phi(u))/np.maximum(ndtr(u)-ndtr(l),1e-12)
kernels={}
for sig in [.06,.1,.14,.22,.4]:
    D=denoise(V,1/np.sqrt(12),sig)
    kernels[f"delta{sig}"]=normker(D.T@D)
    for white in [0,.25,.5,1]:
        C=O@D
        uu,ss,_=np.linalg.svd(O@O.T)
        C=((uu*(np.maximum(ss,1e-8)**(-white)))@uu.T)@C
        kernels[f"delta{sig}-class-w{white}"]=normker(C.T@C)
for ridge in [.01,.1,.3,1,3]:
    X=np.linalg.solve(V.T@V+ridge*np.eye(12),V.T@O.T)
    kernels[f"inverseC-{ridge}"]=normker(X@X.T)
    kernels[f"positive-inverseC-{ridge}"]=normker(np.maximum(X,0)@np.maximum(X,0).T)
old=np.load("/work/loo_weight_models.npz")
for n,k in zip(old["kernel_names"],old["kernels"]):kernels[str(n)]=k
base=[(n,k) for n,k in kernels.items() if n.startswith("delta") or n.startswith("inverse")]
KV=normker(V.T@V)
for n,k in base:
    for mix in [.3,.6]:
        kernels[f"{n}+V{mix}"]=(1-mix)*k+mix*KV
sets=old["goodsets"]; masks=[tuple(sorted(set(range(12))-set(k))) for k in sets]
allres=[]
for sig in [1,2,4]:
    Y=np.stack([gaussian_filter(row.reshape(28,28),sig).ravel() for row in A])
    Y-=Y.mean(1,keepdims=True);Y/=np.linalg.norm(Y,axis=1,keepdims=True)
    S=Y@Y.T
    Ss=np.stack([S[np.ix_(k,k)] for k in sets])
    best=np.full(len(sets),np.inf);names=np.full(len(sets),"",dtype="<U80");ridges=np.zeros(len(sets))
    for name,K in kernels.items():
        KGs=np.stack([K[np.ix_(k,k)] for k in sets])
        for ridge in [.001,.01,.03,.1,.3,1,3]:
            inv=np.linalg.inv(KGs+ridge*np.eye(9)[None])
            R=inv/np.diagonal(inv,axis1=1,axis2=2)[:,:,None]
            scores=np.einsum("bik,bkl,bil->b",R,Ss,R)/9
            upd=scores<best;best[upd]=scores[upd];names[upd]=name;ridges[upd]=ridge
    inds=np.argsort(best)
    print("SIGMA",sig)
    for i in inds[:12]:print(masks[i],round(float(best[i]),4),names[i],ridges[i])
    for mask in [(4,5,10),(1,4,5),(1,3,5)]:
        i=masks.index(mask);print("specific",mask,int(np.where(inds==i)[0][0]),best[i],names[i],ridges[i])
    allres.append((best,names,ridges))
np.savez("/work/denoised_models.npz",sets=sets,kernels=np.stack(list(kernels.values())),
         kernel_names=np.array(list(kernels)),scores=np.stack([r[0] for r in allres]),
         names=np.stack([r[1] for r in allres]),ridges=np.stack([r[2] for r in allres]))
