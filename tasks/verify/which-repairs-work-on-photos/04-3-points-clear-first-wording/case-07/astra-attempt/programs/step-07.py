# WHY: Test weight quantization fingerprints and monotone-update structure; all comparisons are between weight tensors.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,As,Bs=(z[k] for k in ["A","B","As","Bs"])
D1=As-A; D2=Bs-B
donors=np.array([0,1,2,3,5,6,8,9,10])
for j in range(10):
    d=D2[j,donors,:-1]
    print(j,"donor weight negative count",np.sum(d < -1e-7),"range",d.min(),d.max(),
          "donor bias changes",D2[j,donors,-1])
def qerr(X):
    f=X.astype(np.float32)
    ulp=np.abs(np.spacing(f).astype(np.float64))
    err=np.abs(X-f.astype(np.float64))/np.maximum(ulp,1e-30)
    return np.mean(err),np.median(err),np.mean(err<1e-5),np.linalg.norm(X-f.astype(np.float64))
print("\nQuantization at submitted strengths (mean/median ULP error, exact fraction, absolute norm)")
for j in range(10):
    print(j,qerr(Bs[j,:,:-1]))
# Search rational strengths for a float32 head underlying each full-rank second-layer edit.
print("\nBest quantization fingerprints on scale grid, source + scale*edit (weights, excluding biases)")
scales=np.unique(np.r_[np.arange(.05,4.001,.0025),1/np.arange(.1,3.001,.025)])
for j in [1,2,4,5,6,7,8]:
    scores=[]
    for c in scales:
        score=qerr(B[:,:-1]+c*D2[j,:,:-1])[0]
        scores.append(score)
    inds=np.argsort(scores)[:8]
    print(j,[(round(float(scales[k]),8),round(float(scores[k]),8)) for k in inds])
# Check the candidate-7 direction at simple rollback scales in detail.
for c in [.5,2/3,.75,.8,1.,1.1,1.25,1.5,2.]:
    print("7 scale",c,qerr(B[:,:-1]+c*D2[7,:,:-1]))
