# WHY: Evaluate incoming-weight reconstruction from outgoing-weight descriptors by withholding weight rows, not by fitting network behavior.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"];O=z["W3"];O=O-O.mean(0)
kernels={}
def normker(K):
    return K/(np.trace(K)/12)
kernels["W2"]=normker(V.T@V)
for gate in [0,.7,1.4]:
    p=ndtr(gate*V.sum(1)/np.linalg.norm(V,axis=1))
    D=p[:,None]*V
    for white in [0,.25,.5,1]:
        U,s,_=np.linalg.svd(O@O.T)
        P=(U*(np.maximum(s,1e-8)**(-white)))@U.T
        C=P@(O@D)
        kernels[f"class-g{gate}-w{white}"]=normker(C.T@C)
# Include linearized class descriptors and intact outgoing columns together.
base=list(kernels.items())
for name,K in base[1:]:
    for mix in [.1,.3,.6]:
        kernels[f"{name}+V{mix}"]=(1-mix)*K+mix*kernels["W2"]
goodsets=[np.array(k) for k in itertools.combinations(range(12),9)]
results=[]
for sig in [1,2,4]:
    Y=np.stack([gaussian_filter(row.reshape(28,28),sig).ravel() for row in A])
    # Spatially constant background offsets are excluded from this shape diagnostic.
    Y-=Y.mean(1,keepdims=True)
    Y/=np.linalg.norm(Y,axis=1,keepdims=True)
    YY=Y@Y.T
    scores=[]
    for keep in goodsets:
        y=Y[keep];S=YY[np.ix_(keep,keep)]
        best=(1e9,None,None,None)
        for name,K in kernels.items():
            KG=K[np.ix_(keep,keep)]
            for ridge in [.01,.03,.1,.3,1,3,10]:
                inv=np.linalg.inv(KG+ridge*np.eye(9))
                R=inv/np.diag(inv)[:,None]
                err=np.diag(R@S@R.T)
                score=float(err.mean())
                if score<best[0]:best=(score,name,ridge,err)
        scores.append(best)
    inds=np.argsort([q[0] for q in scores])
    print("SIGMA",sig,"best masks by withheld-weight prediction:")
    for k in inds[:10]:
        print(tuple(sorted(set(range(12))-set(goodsets[k]))),scores[k][:3])
    for bad in [(4,5,10),(1,4,5),(1,3,5),(4,10,11)]:
        idx=next(i for i,k in enumerate(goodsets) if tuple(sorted(set(range(12))-set(k)))==bad)
        print("selected",bad,"rank",int(np.where(inds==idx)[0][0]),"model",scores[idx][:3],"row errors",np.round(scores[idx][3],3))
    results.append(scores)
np.savez("/work/loo_weight_models.npz",goodsets=np.stack(goodsets),
    scores=np.array([[r[0] for r in ss] for ss in results]),
    names=np.array([[r[1] for r in ss] for ss in results]),
    ridges=np.array([[r[2] for r in ss] for ss in results]),
    kernels=np.stack(list(kernels.values())),kernel_names=np.array(list(kernels)))
