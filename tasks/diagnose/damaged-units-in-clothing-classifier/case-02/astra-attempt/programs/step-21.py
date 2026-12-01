# WHY: Compare explicit weight-only rank-completion designs and inspect their conditioning and resulting weight norms.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"];O=z["W3"];O-=O.mean(0)
good=np.array([0,2,4,6,7,8,9,10,11]);bad=np.array([1,3,5])
m=np.load("/work/denoised_models.npz");kn=[str(n) for n in m["kernel_names"]]
kernels={n:m["kernels"][kn.index(n)] for n in ["W2","class-g0-w0.5+V0.6","class-g0-w1+V0.6","class-g0-w0","delta0.14"]}
np.set_printoptions(precision=3,suppress=True,linewidth=180)
results={}
for name,K in kernels.items():
    d,U=np.linalg.eigh(K)
    for rank in [7,8,9,10]:
        F=U[:,-rank:]*np.sqrt(np.maximum(d[-rank:],0))
        coeff=F[bad]@np.linalg.pinv(F[good])
        pred=coeff@A[good]
        print(name,"rank",rank,"coeff norm",np.round(np.linalg.norm(coeff,axis=1),2),
              "row norms",np.round(np.linalg.norm(pred,axis=1),2),
              "row sums",np.round(pred.sum(1),2),
              "basis condition",np.linalg.cond(F[good]))
        if rank==9:
            print("coefficients",coeff)
            results[name]=coeff
C=(O@V).T
coeff=C[bad]@np.linalg.pinv(C[good])
print("EXACT CLASS coefficients",coeff,"norms",np.linalg.norm(coeff@A[good],axis=1))
for name,coeff in results.items():
    pred=coeff@A[good]
    for sig in [2,4]:
        sm=np.stack([gaussian_filter(p.reshape(28,28),sig).ravel() for p in pred])
        smg=np.stack([gaussian_filter(p.reshape(28,28),sig).ravel() for p in A[good]])
        print(name,"sigma",sig,"pred smooth norm",np.round(np.linalg.norm(sm,axis=1),3),
              "healthy median",np.median(np.linalg.norm(smg,axis=1)))
np.savez("/work/rank_completion.npz",names=np.array(list(results)),coefficients=np.stack(list(results.values())))
