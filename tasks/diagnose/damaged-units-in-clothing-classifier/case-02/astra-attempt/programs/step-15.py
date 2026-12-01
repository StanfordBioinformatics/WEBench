# WHY: Test affine and nonlinear outgoing-weight kernels and inspect spatial weight spectra, using weights only.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
from scipy.fft import dctn
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"];O=z["W3"]
old=np.load("/work/denoised_models.npz")
names0=[str(n) for n in old["kernel_names"]]
chosen=["W2","delta0.14","class-g0-w0.5+V0.6","class-g0-w1+V0.6","class-g0-w0","delta0.06+V0.6"]
kernels={}
for name in chosen:
    K=old["kernels"][names0.index(name)]
    for norm in [False,True]:
        if norm:K=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
        for bias in [.1,.3,1,3,10,100]:
            kernels[f"{name}-norm{norm}-bias{bias}"]=K+bias*np.ones((12,12))
        R=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
        for power in [2,3]:
            kernels[f"{name}-norm{norm}-poly{power}"]=K+.3*R**power
sets=old["sets"]; masks=[tuple(sorted(set(range(12))-set(k))) for k in sets]
bestmodels=[]
for sig in [1,2,4]:
    Y=np.stack([gaussian_filter(row.reshape(28,28),sig).ravel() for row in A])
    Y-=Y.mean(1,keepdims=True);Y/=np.linalg.norm(Y,axis=1,keepdims=True)
    S=Y@Y.T;Ss=np.stack([S[np.ix_(k,k)] for k in sets])
    best=np.full(len(sets),np.inf);bn=np.full(len(sets),"",dtype="<U100");br=np.zeros(len(sets))
    for name,K in kernels.items():
        KK=np.stack([K[np.ix_(k,k)] for k in sets])
        for ridge in [.001,.03,.1,.3,1,3]:
            P=np.linalg.inv(KK+ridge*np.eye(9)[None])
            R=P/np.diagonal(P,axis1=1,axis2=2)[:,:,None]
            scores=np.einsum("bik,bkl,bil->b",R,Ss,R)/9
            up=scores<best;best[up]=scores[up];bn[up]=name;br[up]=ridge
    inds=np.argsort(best)
    print("sigma",sig,"top affine models")
    for i in inds[:8]:print(masks[i],round(float(best[i]),4),bn[i],br[i])
    for mask in [(4,5,10),(1,4,5),(1,3,5)]:
        i=masks.index(mask);print("specific",mask,best[i],bn[i],br[i])
    bestmodels.append((best,bn,br))
print("Spatial statistics: row, TV energy, reflection cosine, DCT band energies")
for j in range(12):
    im=A[j].reshape(28,28);co=dctn(im,norm="ortho");rr,cc=np.mgrid[:28,:28];freq=np.sqrt(rr*rr+cc*cc)
    tv=np.mean(np.diff(im,axis=0)**2)+np.mean(np.diff(im,axis=1)**2)
    refl=np.sum(im*im[:,::-1])/np.sum(im**2)
    bands=[np.sum(co[(freq>=lo)&(freq<hi)]**2) for lo,hi in [(0,3),(3,6),(6,12),(12,20),(20,40)]]
    print(j,round(tv,5),round(refl,3),np.round(bands,3))
np.savez("/work/affine_models.npz",sets=sets,kernels=np.stack(list(kernels.values())),
         kernel_names=np.array(list(kernels)),scores=np.stack([r[0] for r in bestmodels]),
         names=np.stack([r[1] for r in bestmodels]),ridges=np.stack([r[2] for r in bestmodels]))
