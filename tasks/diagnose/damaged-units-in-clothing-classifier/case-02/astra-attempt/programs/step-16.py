# WHY: Test spectral denoising and diagonal-noise subtraction in outgoing-weight Gram matrices, using withheld weight rows as targets.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"]
old=np.load("/work/denoised_models.npz")
names0=[str(n) for n in old["kernel_names"]]
base={n:old["kernels"][names0.index(n)] for n in ["W2","delta0.14","class-g0-w0.5+V0.6","class-g0-w1+V0.6","class-g0-w0"]}
kernels={}
for name,K in base.items():
    d,U=np.linalg.eigh(K)
    for remove in [0,.1,.2,.3,.4,.5,.6,.7,.8]:
        dd=np.maximum(d-remove,1e-6)
        Q=(U*dd)@U.T;Q/=np.trace(Q)/12
        kernels[f"{name}-subtract{remove}"]=Q
    for power in [1.5,2,3,4]:
        Q=(U*d**power)@U.T;Q/=np.trace(Q)/12
        kernels[f"{name}-power{power}"]=Q
sets=old["sets"];masks=[tuple(sorted(set(range(12))-set(k))) for k in sets]
results=[]
for sig in [0,1,2,4]:
    Y=np.stack([gaussian_filter(row.reshape(28,28),sig).ravel() for row in A])
    Y-=Y.mean(1,keepdims=True);Y/=np.linalg.norm(Y,axis=1,keepdims=True)
    S=Y@Y.T;Ss=np.stack([S[np.ix_(k,k)] for k in sets])
    best=np.full(len(sets),np.inf);bn=np.full(len(sets),"",dtype="<U100");br=np.zeros(len(sets))
    for name,K in kernels.items():
        KK=np.stack([K[np.ix_(k,k)] for k in sets])
        for ridge in [.001,.01,.03,.1,.3,1]:
            P=np.linalg.inv(KK+ridge*np.eye(9)[None])
            R=P/np.diagonal(P,axis1=1,axis2=2)[:,:,None]
            scores=np.einsum("bik,bkl,bil->b",R,Ss,R)/9
            up=scores<best;best[up]=scores[up];bn[up]=name;br[up]=ridge
    order=np.argsort(best)
    print("sigma",sig)
    for i in order[:10]:print(masks[i],round(float(best[i]),4),bn[i],br[i])
    for mask in [(4,5,10),(1,4,5),(1,3,5),(3,5,10)]:
        i=masks.index(mask);print("specific",mask,int(np.where(order==i)[0][0]),best[i],bn[i],br[i])
    results.append((best,bn,br))
np.savez("/work/spectral_models.npz",sets=sets,kernels=np.stack(list(kernels.values())),
         kernel_names=np.array(list(kernels)),scores=np.stack([r[0] for r in results]),
         names=np.stack([r[1] for r in results]),ridges=np.stack([r[2] for r in results]))
