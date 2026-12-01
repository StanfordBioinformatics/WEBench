# WHY: Construct angular path-Gram descriptors from weight directions and test reconstruction of withheld weight rows.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"];O=z["W3"];O-=O.mean(0)
R=V@V.T;R/=np.sqrt(np.outer(np.diag(R),np.diag(R)));R=np.clip(R,-1,1)
angle=(np.pi-np.arccos(R))/(2*np.pi)
reluker=(np.sqrt(np.maximum(0,1-R*R))+(np.pi-np.arccos(R))*R)/(2*np.pi)
kernels={}
U,s,_=np.linalg.svd(O@O.T)
for white in [0,.25,.5,1]:
    oo=((U*np.maximum(s,1e-8)**(-white))@U.T)@O
    GG=oo.T@oo
    for kind,G in [("angle",angle),("relu",reluker),("diagonal",np.eye(64))]:
        for base in [0,.25,.5,.75,1]:
            P=base*np.ones((64,64))+(1-base)*G
            K=V.T@(GG*P)@V
            K/=np.trace(K)/12
            for power in [1,2,3]:
                d,Q=np.linalg.eigh(K)
                KK=(Q*np.maximum(d,1e-9)**power)@Q.T;KK/=np.trace(KK)/12
                kernels[f"{kind}-w{white}-base{base}-p{power}"]=KK
sets=np.load("/work/denoised_models.npz")["sets"]
masks=[tuple(sorted(set(range(12))-set(k))) for k in sets]
results=[]
for sig in [1,2,4]:
    Y=np.stack([gaussian_filter(a.reshape(28,28),sig).ravel() for a in A])
    Y-=Y.mean(1,keepdims=True);Y/=np.linalg.norm(Y,axis=1,keepdims=True)
    S=Y@Y.T;Ss=np.stack([S[np.ix_(k,k)] for k in sets])
    best=np.full(len(sets),np.inf);bn=np.full(len(sets),"",dtype="<U100");br=np.zeros(len(sets))
    for name,K in kernels.items():
        KK=np.stack([K[np.ix_(k,k)] for k in sets])
        for ridge in [.001,.01,.03,.1,.3,1,3]:
            P=np.linalg.inv(KK+ridge*np.eye(9)[None])
            T=P/np.diagonal(P,axis1=1,axis2=2)[:,:,None]
            scores=np.einsum("bik,bkl,bil->b",T,Ss,T)/9
            up=scores<best;best[up]=scores[up];bn[up]=name;br[up]=ridge
    order=np.argsort(best)
    print("sigma",sig)
    for i in order[:8]:print(masks[i],round(float(best[i]),4),bn[i],br[i])
    for mask in [(1,3,5),(4,5,10),(1,4,5),(3,5,10)]:
        i=masks.index(mask);print("specific",mask,best[i],bn[i],br[i])
    results.append((best,bn,br))
np.savez("/work/angular_models.npz",sets=sets,kernels=np.stack(list(kernels.values())),
         kernel_names=np.array(list(kernels)),scores=np.stack([r[0] for r in results]),
         names=np.stack([r[1] for r in results]),ridges=np.stack([r[2] for r in results]))
