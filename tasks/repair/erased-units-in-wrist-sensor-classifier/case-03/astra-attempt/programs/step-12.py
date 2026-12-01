# WHY: Evaluate cross-layer moment anchors using only weight summaries and leave-one-unit-out weight prediction.
import numpy as np
from scipy.fft import dct
from itertools import combinations
z=np.load("/work/weights.npz")
A=z["W1"]; a=z["b1"]; B=z["W2"]; C=z["W3"]; c=z["b3"]; D=z["W4"]; d=z["b4"]
good=np.flatnonzero(np.linalg.norm(B,axis=1)>1)
q=np.c_[dct(A[:,:48],norm="ortho",axis=1),dct(A[:,48:],norm="ortho",axis=1)]
fa={
 "constant":np.ones(320),"b1":a,"b1_abs":np.abs(a),"b1sq":a*a,
 "HRmean":q[:,0],"stepsmean":q[:,48],
 "HRnorm":np.linalg.norm(A[:,:48],axis=1),"stepsnorm":np.linalg.norm(A[:,48:],axis=1),
 "HRnorm2":np.sum(A[:,:48]**2,axis=1),"stepsnorm2":np.sum(A[:,48:]**2,axis=1),
 "HRdct1":q[:,1],"stepsdct1":q[:,49],
 "HRdct2":q[:,2],"stepsdct2":q[:,50],
}
fc={"b3":c,"b3abs":np.abs(c),"b3sq":c*c,"W4Tb4":D.T@d,
    "Dnorm":np.linalg.norm(D,axis=0),"Dnorm2":np.sum(D*D,axis=0),
    "Dmean":D.mean(0),"Dposmean":np.maximum(D,0).mean(0),"Dnegmean":np.minimum(D,0).mean(0),
    "Dmax":D.max(0),"Dmin":D.min(0),"Cnorm2":np.sum(C*C,axis=1),"Cmean":C.mean(1),
    "constant":np.ones(320)}
anames=list(fa); FA=np.column_stack(list(fa.values()))
targets=B@FA
fnames=[]; fs=[]
for nm,F in [("raw",C),("tanh1",np.tanh(C/.1)),("tanh2",np.tanh(C/.2))]:
    for sn,v in fc.items():
        fnames.append(nm+"_"+sn); fs.append(F.T@v)
for nm,F in [("Cnorm2",np.sum(C*C,axis=0)),("Cposnorm2",np.sum(np.maximum(C,0)**2,axis=0)),
             ("Cnegnorm2",np.sum(np.minimum(C,0)**2,axis=0))]:
    fnames.append(nm);fs.append(F)
FS=np.array(fs).T
# Rank candidates by held-out-unit prediction, not in-sample correlation.
def loocv(X,y,ridge):
    pred=[]
    for ii,j in enumerate(good):
        gg=good[good!=j]
        mx=X[gg].mean(0); sx=np.maximum(X[gg].std(0),1e-12)
        xx=(X[gg]-mx)/sx; yy=y[gg]; my=yy.mean()
        coef=np.linalg.solve(xx.T@xx+ridge*np.eye(X.shape[1]),xx.T@(yy-my))
        pred.append(((X[j]-mx)/sx)@coef+my)
    return np.array(pred)
records={}
for k,an in enumerate(anames):
    y=targets[:,k]
    records[an]=[]
    for p in range(len(fnames)):
        for ridge in [1,5,20]:
            pred=loocv(FS[:,[p]],y,ridge)
            r2=1-np.mean((pred-y[good])**2)/np.var(y[good])
            records[an].append((r2,fnames[p],ridge))
    print(an, sorted(records[an],reverse=True)[:4])
# A small mechanistically motivated family of joint features.
families={
 "bias": ["tanh1_b3"],
 "bias_outputbias":["tanh1_b3","tanh1_W4Tb4"],
 "bias_norm":["tanh1_b3","Cnorm2"],
 "bias_outputbias_norm":["tanh1_b3","tanh1_W4Tb4","Cnorm2"],
 "norm_mean":["Cnorm2","raw_constant"],
 "four":["tanh1_b3","tanh1_W4Tb4","Cnorm2","raw_constant"],
}
for nm,ff in families.items():
    X=FS[:,[fnames.index(f) for f in ff]]
    for ridge in [1,5,20]:
        pred=np.column_stack([loocv(X,targets[:,k],ridge) for k in range(len(anames))])
        r2=1-np.mean((pred-targets[good])**2,axis=0)/np.var(targets[good],axis=0)
        print("family",nm,ridge,np.round(r2,2))
np.savez("/work/moment_features.npz",FA=FA,FS=FS,anames=np.array(anames),fnames=np.array(fnames),targets=targets,good=good)
