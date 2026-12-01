# WHY: Compare linear and Adam-motivated normalized weight-direction models for FC1's shared offset.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/geometry.npz")
A=z["A"]; B=z["B"]; Bt=z["Bprojected"]; H=z["H"]; K=z["K"]
Dc=(K@Bt)[:,:128]
S=(H@Bt)[:,:128]
qS=np.linalg.qr(S.T)[0]
m=A[:,:128].mean(1)
s=np.std(Bt[:,:128],axis=0)
mres=m-qS@(qS.T@m)
models={
    "linear": Dc.T,
    "std+0.03": Dc.T/np.sqrt(s[:,None]**2+.03**2),
    "std+0.05": Dc.T/np.sqrt(s[:,None]**2+.05**2),
    "std+0.08": Dc.T/np.sqrt(s[:,None]**2+.08**2),
    "tanh0.08": np.tanh(Dc.T/.08),
    "tanh0.15": np.tanh(Dc.T/.15),
    "sign": np.sign(Dc.T),
}
print("Rowmean norm; residual after group span",np.linalg.norm(m),np.linalg.norm(mres))
for name,F0 in models.items():
    F=F0-qS@(qS.T@F0)
    coef=np.linalg.lstsq(F,mres,rcond=None)[0]
    pred=F@coef
    residual=mres-pred
    # Fixed folds evaluate only the statistical description of weight rows.
    errs=[]
    X=np.column_stack([S.T,F0])
    for fold in range(8):
        test=np.arange(128)%8==fold
        a=np.linalg.lstsq(X[~test],m[~test],rcond=None)[0]
        errs.extend((m[test]-X[test]@a)**2)
    print(name,"coefficients",coef,"explained",1-np.sum(residual**2)/np.sum(mres**2),
          "weight-only CV RMSE",np.sqrt(np.mean(errs)),
          "shift SD",np.std(pred),"bias coefs",np.linalg.lstsq(F,A[:,-1],rcond=None)[0])
print("Across-neuron FC2 centered std quantiles",np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
