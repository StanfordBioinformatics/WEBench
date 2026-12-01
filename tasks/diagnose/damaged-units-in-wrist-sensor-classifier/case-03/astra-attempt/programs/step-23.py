# WHY: Compute affine and whitened weight-derived descriptors for missing-row reconstruction.
import numpy as np
from scipy.optimize import nnls
D=np.load("/work/source.npz"); I=np.load("/work/initial.npz")
B=D["W2"];C=D["W3"];E=D["W4"]; B0=I["W2"]
good=np.setdiff1d(np.arange(12),[0,2,9])
P=(E-E.mean(0))@C@B
q=(E-E.mean(0))@(C@D["b2"]+D["b3"])+D["b4"]-D["b4"].mean()
np.set_printoptions(precision=4,suppress=True,linewidth=180)
desc={}
for name,F,y in [("B",B,D["b2"]),("CB",C@B,C@D["b2"]+D["b3"]),("ECB",P,q)]:
    desc[name+"_affine"]=-np.linalg.lstsq(F,y,rcond=None)[0]
    desc[name+"_affineNN"]=nnls(F,-y)[0]
    desc[name+"_biascos"]=(F.T@y)/np.linalg.norm(F,axis=0)/np.linalg.norm(y)
for name,v in desc.items():print(name,v)
print("Incoming sums and bias\n",np.c_[D["W1"][:,:48].sum(1),D["W1"][:,48:].sum(1),D["b1"]])
# Weighted projection kernels use only matrix decompositions.
Fs={}
for prefix,Q in [("CB",C@B),("ECB",P),("dCB",(C-I["W3"])@B)]:
    for base,M in [("B",B.T@B),("dB",(B-B0).T@(B-B0))]:
        ev,U=np.linalg.eigh(M)
        for power in [.25,.5,1]:
            inverse=(U*np.maximum(ev,1e-6)**(-power))@U.T
            Fs[prefix+"_"+base+"white"+str(power)]=Q@inverse
np.savez("/work/extra_features.npz",**desc,**{"F_"+k:v for k,v in Fs.items()})
print("Saved",len(Fs),"whitened products")
