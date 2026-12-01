# WHY: Build repair candidates by multiscale regression between supplied weight tensors only, preserving every unflagged parameter exactly.
import numpy as np
from scipy.fft import dctn,idctn
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz");A=z["W1"];V=z["W2"];b=z["b1"]
good=np.array([0,2,4,6,7,8,9,10,11]);bad=np.array([1,3,5])
mask=np.zeros(12,dtype=np.float64);mask[bad]=1
m=np.load("/work/denoised_models.npz");kn=[str(n) for n in m["kernel_names"]]
bases={n:m["kernels"][kn.index(n)] for n in ["W2","class-g0-w0.5+V0.6","class-g0-w1+V0.6","delta0.14"]}
models=[]
for name,K0 in bases.items():
    d,U=np.linalg.eigh(K0)
    for power in [1,1.5,2,3,4]:
        K=(U*np.maximum(d,1e-9)**power)@U.T
        K/=np.trace(K)/12
        for intercept in [0,.1,1]:
            KK=K+intercept
            for ridge in [.03,.1,.3,1,3]:
                kg=KK[np.ix_(good,good)]
                inv=np.linalg.inv(kg+ridge*np.eye(9))
                T=np.eye(9)-inv/np.diag(inv)[:,None]
                C=KK[np.ix_(bad,good)]@inv
                models.append((f"{name}/power{power}/intercept{intercept}/ridge{ridge}",T,C))
# Also include zero and common-mean weight predictors.
T=(np.ones((9,9))-np.eye(9))/8
models.append(("common_mean",T,np.ones((3,9))/9))
models.append(("zero",np.zeros((9,9)),np.zeros((3,9))))
D=dctn(A.reshape(12,28,28),axes=(1,2),norm="ortho")
rr,cc=np.mgrid[:28,:28];freq=np.sqrt(rr*rr+cc*cc)
edges=[0,.5,3,6,10,16,40]
predD=np.zeros((3,28,28))
chosen=[]; cv=np.zeros_like(D[good])
for lo,hi in zip(edges[:-1],edges[1:]):
    sel=(freq>=lo)&(freq<hi);Y=D[good][:,sel]
    candidates=[]
    for name,T,C in models:
        P=T@Y
        gain=float(np.sum(P*Y)/max(np.sum(P*P),1e-20))
        gain=np.clip(gain,0,2)
        err=np.sum((gain*P-Y)**2)
        candidates.append((err,name,gain,T,C))
    candidates.sort(key=lambda q:q[0])
    # Average five near-best tensor predictors to reduce small-sample model selection instability.
    top=candidates[:5]
    coeff=sum(q[2]*q[4] for q in top)/len(top)
    predD[:,sel]=coeff@Y
    cv[:,sel]=sum(q[2]*(q[3]@Y) for q in top)/len(top)
    baseline=np.sum(Y*Y)
    print("band",lo,hi,"ncoef",sel.sum(),"best relative MSE",top[0][0]/baseline)
    for q in top:print(q[1],"gain",round(float(q[2]),3),"relative MSE",round(float(q[0]/baseline),4))
    chosen.append((lo,hi,coeff,[(q[1],float(q[2])) for q in top]))
pred=idctn(predD,axes=(1,2),norm="ortho").reshape(3,784)
# Biases use the healthy mean; their scale is too small for reliable cross-unit extrapolation.
newA=A.copy();newb=b.copy();newA[bad]=pred;newb[bad]=np.mean(b[good])
np.savez("/work/multiscale.npz",corrupt_mask=mask,W1=newA.astype(np.float64),b1=newb.astype(np.float64))
print("multiscale row norms",np.linalg.norm(pred,axis=1),"row sums",pred.sum(1),"biases",newb[bad])
for sig in [1,2,4]:
    f=lambda X: np.stack([gaussian_filter(a.reshape(28,28),sig).ravel() for a in X])
    print("sigma",sig,"pred norms",np.linalg.norm(f(pred),axis=1),
          "healthy median",np.median(np.linalg.norm(f(A[good]),axis=1)))
# A fixed bounded spectral comparison candidate.
K=V.T@V;K/=np.trace(K)/12;d,U=np.linalg.eigh(K)
K=(U*d**3)@U.T;K/=np.trace(K)/12
C=K[np.ix_(bad,good)]@np.linalg.inv(K[np.ix_(good,good)]+.2*np.eye(9))
newA=A.copy();newb=b.copy();newA[bad]=C@A[good];newb[bad]=C@b[good]
np.savez("/work/spectral.npz",corrupt_mask=mask,W1=newA,b1=newb)
np.savez("/work/multiscale_design.npz",edges=np.array(edges),coefficients=np.stack([x[2] for x in chosen]),
         cv_rows=idctn(cv,axes=(1,2),norm="ortho").reshape(9,784),good=good,bad=bad)
