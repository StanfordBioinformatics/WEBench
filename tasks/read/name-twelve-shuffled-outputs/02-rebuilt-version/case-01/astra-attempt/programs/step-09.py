# WHY: Estimate channel scales by least squares between folded convolution weights
# and biases, under a stated approximate batch-normalization centering model.
import numpy as np
from scipy.optimize import lsq_linear
np.set_printoptions(precision=3,suppress=True,linewidth=160)
est={}
for layer in [1,2,3,4,5,6]:
    K=W[f"conv{layer}_w"].sum((2,3))
    if layer==4:
        KK=np.zeros((96,96))
        for g in range(4): KK[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
        K=KK
    b=W[f"conv{layer}_b"]
    if layer==1:
        x=np.linalg.lstsq(K,-b,rcond=None)[0]
        print("RGB mean estimate",x,"residual RMS",np.sqrt(np.mean((K@x+b)**2)))
        est["rgb"]=x
        continue
    # Weak ridge avoids fitting uncertain beta offsets with unstable directions.
    scale=np.linalg.norm(K)/np.sqrt(K.shape[1])
    KK=np.vstack([K,.15*scale*np.eye(K.shape[1])])
    bb=np.r_[-b,np.full(K.shape[1],.15*scale*.5)]
    fit=lsq_linear(KK,bb,bounds=(0,np.inf),tol=1e-10)
    x=fit.x
    print("input to",layer,"mean/min/max",x.mean(),x.min(),x.max(),
          "residual RMS",np.sqrt(np.mean((K@x+b)**2)),
          "bias RMS",np.sqrt(np.mean(b*b)))
    print(x)
    est[f"m{layer-1}"]=x
np.savez("/work/bias_scale_estimates.npz",**est)
