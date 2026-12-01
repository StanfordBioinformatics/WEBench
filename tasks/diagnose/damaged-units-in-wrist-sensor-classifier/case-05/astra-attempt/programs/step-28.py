# WHY: Finalize the weight-only repair ensemble and verify exact preservation of every unflagged parameter.
import numpy as np,pickle
from scipy.optimize import minimize
from scipy.fft import idct
S=np.load("/work/source.npz")
with open("/work/ensemble_details.pkl","rb") as f:details,P,Pf=pickle.load(f)
with open("/work/mean_augment_models.pkl","rb") as f:aug,stats,bases=pickle.load(f)
with open("/work/mean_extra_models.pkl","rb") as f:extra,stats2,bases2=pickle.load(f)
bad=np.array([1,3,9]);good=np.array([0,2,4,5,6,7,8,10,11])
rs,w,_,_=details["mean"]
oldpred=sum(wi*r[2] for wi,r in zip(w,rs))
olderr=sum(wi*r[3] for wi,r in zip(w,rs))
rec=[(np.mean(olderr**2),"previous ensemble",oldpred,olderr)]
wanted=[
    (aug,"DCB",("update_bias_slope","out_bias_cos")),
    (extra,"DCB",("CBcancel","update_bias_slope")),
    (extra,"DCB",("Bcancel","update_bias_slope")),
    (extra,"DCB",("dBcancel","out_bias_cos")),
    (extra,"DCB",("DCBcancel","out_bias_cos")),
    (aug,"Dnorm",("update_bias_slope",))]
for src,bn,ns in wanted:
    r=min((r for r in src if r[1][0]==bn and r[1][1]==ns),key=lambda r:r[0])
    rec.append((r[0],r[1],r[2],-r[3]))
E=np.stack([r[3] for r in rec],2)
scores=np.array([r[0] for r in rec])
prior=np.exp(-(scores/scores.min()-1));prior/=prior.sum()
def fitw(EE,reg):
    Q=np.einsum("ucm,ucn->mn",EE,EE)/(EE.shape[0]*EE.shape[1])
    scale=np.mean(np.diag(Q))
    sol=minimize(lambda w:w@Q@w+reg*scale*np.sum((w-prior)**2),prior,
        jac=lambda w:2*Q@w+2*reg*scale*(w-prior),method="SLSQP",
        bounds=[(0,1)]*len(prior),
        constraints={"type":"eq","fun":lambda w:w.sum()-1,"jac":lambda w:np.ones_like(w)},
        options={"ftol":1e-14,"maxiter":300})
    return sol.x
cv=[]
for reg in [0,.03,.1,.3,1,3,10,100]:
    err=np.array([E[j]@fitw(np.delete(E,j,axis=0),reg) for j in range(9)])
    unit=np.mean(err**2,axis=1)
    cv.append((unit.mean(),reg,unit.std(ddof=1)/3))
best=min(cv)
selected=max((r for r in cv if r[0]<=best[0]+best[2]),key=lambda r:r[1])
w=fitw(E,selected[1])
pred=sum(wi*r[2] for wi,r in zip(w,rec))
Pf[:,[0,48]]=pred
A=S["W1"].copy();b=S["b1"].copy()
A[bad]=idct(Pf[:,:96].reshape(3,2,48),axis=2,norm="ortho").reshape(3,96)
b[bad]=Pf[:,96]
mask=np.zeros(12,dtype=np.float64);mask[bad]=1
np.savez("/work/answer.npz",corrupt_mask=mask,W1=A.astype(np.float64),b1=b.astype(np.float64))
np.set_printoptions(precision=7,suppress=True)
print("mean ensemble weight-only CV",cv,"selected",selected)
for wi,r in zip(w,rec):print("ensemble coefficient",wi,"model",r[1])
print("flagged units",np.flatnonzero(mask))
print("repaired HR means / step means / biases",np.c_[A[bad,:48].mean(1),A[bad,48:].mean(1),b[bad]])
print("repaired row norms",np.linalg.norm(A[bad],axis=1))
print("unflagged W1 exactly preserved",np.array_equal(A[good],S["W1"][good]))
print("unflagged b1 exactly preserved",np.array_equal(b[good],S["b1"][good]))
print("all finite",np.isfinite(A).all() and np.isfinite(b).all())
with open("/work/final_design.pkl","wb") as f:pickle.dump((rec,w,cv,Pf),f)
