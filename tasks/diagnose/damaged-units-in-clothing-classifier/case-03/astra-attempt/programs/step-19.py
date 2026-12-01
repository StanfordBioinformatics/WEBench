# WHY: Construct a repair solely from cross-layer weight alignment, preserving every unflagged row and bias exactly.
import numpy as np
from scipy.ndimage import gaussian_filter
s=np.load("/work/source.npz")
A=s["W1"]; b=s["b1"]
bad=np.array([1,4,8]); good=np.array([i for i in range(12) if i not in bad])
ks=np.load("/work/weight_kernels.npz")
names=["B0c0","B0c1","B1c0","B1c1","B2c0","B2c1","Cneg"]
# Fixed multiscale weight-space comparisons; no examples or network behavior enter this choice.
targets=[]
for sigma in [0,1,3]:
    targets.append(np.array([gaussian_filter(a.reshape(28,28),sigma).ravel() for a in A[good]]))
records=[]; maps=[]
for name in names:
    K=ks[name]
    best=None
    for mean in [.1,.3,1]:
        for ridge in [.03,.1,.3,1]:
            Kg=K[np.ix_(good,good)]+mean
            inv=np.linalg.inv(Kg+ridge*np.eye(len(good)))
            P=np.eye(len(good))-inv/np.diag(inv)[:,None]
            cosines=[]
            for Y in targets:
                pred=P@Y
                cs=np.sum(pred*Y,axis=1)/(np.linalg.norm(pred,axis=1)*np.linalg.norm(Y,axis=1)+1e-30)
                cosines.append(float(np.mean(cs)))
            score=float(np.mean(cosines))
            if best is None or score>best[0]:
                coef=(K[np.ix_(bad,good)]+mean)@inv
                best=(score,mean,ridge,coef,cosines)
    score,mean,ridge,coef,cosines=best
    records.append((name,score,mean,ridge,cosines))
    maps.append(coef)
quality=np.array([r[1] for r in records])
weights=np.exp((quality-quality.max())/.05)
weights/=weights.sum()
coef=np.einsum("i,ijk->jk",weights,np.array(maps))
pred=coef@A[good]
pred_bias=coef@b[good]
target_norm=float(np.median(np.linalg.norm(A[good],axis=1)))
gain=target_norm/np.linalg.norm(pred,axis=1)
repaired=A.copy(); repaired_bias=b.copy()
repaired[bad]=pred*gain[:,None]
repaired_bias[bad]=pred_bias*gain
mask=np.zeros(12,dtype=np.float64); mask[bad]=1.
np.savez("/work/answer.npz",corrupt_mask=mask,W1=repaired.astype(np.float64),b1=repaired_bias.astype(np.float64))
np.savez("/work/repair_design.npz",bad=bad,good=good,coefficients=coef,gain=gain,ensemble_weights=weights)
print("weight-only model records")
for rec,w in zip(records,weights): print(rec,"ensemble weight",round(float(w),4))
print("chosen units",bad)
print("coefficients",np.round(coef,4))
print("unscaled predicted norms",np.linalg.norm(pred,axis=1))
print("norm target",target_norm,"gains",gain)
print("new biases",repaired_bias[bad])
print("new row means",repaired[bad].mean(1))
print("unflagged rows identical",np.array_equal(repaired[good],A[good]))
print("unflagged biases identical",np.array_equal(repaired_bias[good],b[good]))
print("finite",np.isfinite(repaired).all() and np.isfinite(repaired_bias).all())
