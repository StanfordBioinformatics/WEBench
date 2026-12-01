# WHY: Refine a low-rank inverse using stable output-offset estimates and the unchanged trunk's weight geometry.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz"); di=np.load("/work/weight_diagnostics.npz")
A=z["fc1_w"]; B=z["fc2_w"]; K=z["conv6_w"].reshape(128,-1)
delta=di["first_layer_displacement"]
donors=np.array([2,3,4,7,8,9]); receivers=np.array([11,11,10,10,10,11])
Br=B.copy(); Br[donors]+=.0245; Br[[10,11]]-=.0156
C=Br-Br.mean(0)
Ac=A-A.mean(1,keepdims=True)
F=np.linalg.pinv(C@C.T+.1*np.eye(12))@C@Ac
D=(C[donors]-C[receivers]).T
Fs=F[donors]
mask=~np.eye(128,dtype=bool)
def G(X,center):
    if center: X=X-X.mean(1,keepdims=True)
    gg=X@X.T; dn=np.sqrt(np.maximum(np.diag(gg),1e-20))
    return gg/np.outer(dn,dn)
def corr(g,h):return np.corrcoef(g[mask],h[mask])[0,1]
np.set_printoptions(precision=6,suppress=True)
allfits=[]
for cent in [False,True]:
    target=G(K,cent)
    def make(p,mode):
        if mode=="common": t=np.full(6,p[1])
        elif mode=="groups": t=np.where(receivers==10,p[1],p[2])
        else: t=p[1:]
        return A-p[0]*delta[:,None]+(D*t[None,:])@Fs
    for mode,init in [("common",[1,.28]),("groups",[1,.28,.28]),("individual",[1]+[.28]*6)]:
        obj=lambda p:-corr(target,G(make(p,mode).T,cent))
        opt=minimize(obj,init,method="L-BFGS-B",bounds=[(0,2)]+[(0,.9)]*(len(init)-1))
        print("center",cent,mode,"amplitude and shear t=gamma/(1-gamma)",opt.x,"corr",-opt.fun)
        if mode=="common": allfits.append(opt.x)
pmean=np.mean(allfits,axis=0)
At=A-pmean[0]*delta[:,None]+pmean[1]*D@Fs
print("averaged common fit",pmean,"gamma",pmean[1]/(1+pmean[1]))
print("edit rms",np.sqrt(np.mean((At-A)**2)),
      "uniform rms",np.std(pmean[0]*delta),"class-specific rms",np.sqrt(np.mean((pmean[1]*D@Fs)**2)))
np.savez("/work/refined_weight_inverse.npz",fc1_w=At,fc2_w=Br,D=D,F=Fs,alpha=pmean[0],shear_t=pmean[1])
