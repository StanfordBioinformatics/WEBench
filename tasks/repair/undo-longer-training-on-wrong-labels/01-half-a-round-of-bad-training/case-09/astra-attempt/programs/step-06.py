# WHY: Calibrate an Adam-style output-weight correction and compare mechanistic first-layer drift models against weights alone.
import numpy as np
from scipy.special import expit, softmax
from scipy.optimize import lsq_linear
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
rem=np.array([2,5,7,9,10,11]); tar=np.array([4,8]); match=np.array([8,4,8,4,8,4]); cats=np.array([0,1,3,6])
qs=np.linspace(.1,.95,18)
Q=np.quantile(B,qs,axis=1)
desired=Q[:,cats].mean(1)-Q[:,rem].mean(1)
s=expit((Q[:,rem]+.07)/.035).mean(1)
X=np.c_[1-s,s]
# Mildly emphasize central/upper quantiles, where output-weight damage is most identifiable.
weights=np.where(qs>=.5,1.5,1.)
coef=lsq_linear(X*weights[:,None],desired*weights,bounds=([0,0],[.049,.049])).x
drem=coef[0]+(coef[1]-coef[0])*expit((B[rem]+.07)/.035)
upper=np.array([.7,.8,.9,.95])
Qu=np.quantile(B,upper,axis=1)
dtar=float(np.mean(Qu[:,tar].mean(1)-Qu[:,cats].mean(1)))
print("Removed offset low/high",coef,"recipient constant",dtar)
print("Quantile, observed removal shift, modeled shift")
print(np.c_[qs,desired,X@coef])
B0=B.copy(); B0[rem]+=drem; B0[tar]-=dtar
Bm=(B+B0)/2
print("B0 row means",B0.mean(1))
print("B0 row stds",B0.std(1))
rng=np.random.default_rng(154)
fold=np.empty(128,dtype=int); fold[rng.permutation(128)]=np.arange(128)%8
am=A.mean(1)
N=(B0.std(0)-B0.std(0).mean())[:,None]
def regression(direction):
    X=np.c_[np.ones(128),direction,N]
    coeff=np.linalg.lstsq(X,am,rcond=None)[0]
    res=am-X@coeff
    cv=np.empty(128)
    for k in range(8):
        mask=fold!=k
        cv[~mask]=X[~mask]@np.linalg.lstsq(X[mask],am[mask],rcond=None)[0]
    return np.sqrt(np.mean((cv-am)**2)),np.std(res),coeff
results=[]
for beta in [5,10,15,20,30]:
    q=softmax(beta*B0,axis=0)
    dr=Bm[match]-Bm[rem]
    dc=Bm[cats]-Bm[tar].mean(0)
    mr=(q[rem]*dr).sum(0); vr=(q[rem]*dr**2).sum(0)
    mc=(q[cats]*dc).sum(0); vc=(q[cats]*dc**2).sum(0)
    for rho in [0,.1,.2,.4,.6,.8,1.2]:
        m=mr+rho*mc; var=vr+rho*rho*vc
        for noise in [.15,.3,.6,1.2]:
            direction=m/np.sqrt(m*m+noise*var+1e-12)
            cv,res,coeff=regression(direction)
            results.append((cv,res,beta,rho,noise,coeff))
for r in sorted(results,key=lambda x:x[0])[:20]:
    print("joint CV,residual,beta,cat-strength,noise,coeff",r)
# Retain the calibrated output estimate for subsequent weight-only analysis.
np.savez("/work/calibration.npz",B0=B0,drem=drem,dtar=dtar,deleted_offset_endpoints=coef)
