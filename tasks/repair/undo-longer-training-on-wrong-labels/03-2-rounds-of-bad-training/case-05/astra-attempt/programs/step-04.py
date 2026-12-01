# WHY: Compare mechanistic models of optimizer drift using only entries of the head weight tensors.
import numpy as np
from scipy.optimize import least_squares
W=np.load("/work/weights.npz"); A=W["fc1_w"]; B=W["fc2_w"]
y=A.mean(1)
lost=[4,7,8,2,3,9]; targets=[10,10,10,11,11,11]
diff=(B[targets]-B[lost]).T
diff-=diff.mean(0)
D=np.c_[diff[:,:3].mean(1), diff[:,3:].mean(1)]
common=B.mean(0); common-=common.mean()
base=np.c_[np.ones(128),common]
def model(p, typ):
    if typ=="linear":
        return p[0]+p[1]*common+p[2]*D[:,0]+p[3]*D[:,1]
    if typ=="tanh":
        return p[0]+p[1]*common+p[2]*np.tanh(p[3]*D[:,0]+p[4]*D[:,1]+p[5])
    if typ=="rms":
        d=diff.copy()
        d[:,:3]*=np.exp(p[3])
        return p[0]+p[1]*common+p[2]*d.mean(1)/np.sqrt((d*d).mean(1)+np.exp(p[4])**2)
    if typ=="two_tanh":
        return p[0]+p[1]*common+p[2]*np.tanh(p[3]*D[:,0]+p[4])+p[5]*np.tanh(p[6]*D[:,1]+p[7])
init={"linear":[0,.1,.1,.1],
      "tanh":[0,.1,.025,5,5,0],
      "rms":[0,.1,.025,0,-3],
      "two_tanh":[0,.1,.02,5,0,.02,5,0]}
rng=np.random.default_rng(8); folds=np.array_split(rng.permutation(128),8)
saved={}
for typ,p0 in init.items():
    fit=least_squares(lambda p:model(p,typ)-y,p0,max_nfev=2000)
    pred=model(fit.x,typ); err=y-pred
    cv=np.empty(128)
    for test in folds:
        train=np.setdiff1d(np.arange(128),test)
        f=least_squares(lambda p:(model(p,typ)-y)[train],p0,max_nfev=2000)
        cv[test]=model(f.x,typ)[test]
    print(typ,"parameters",fit.x,"residual sd",err.std(),"CV RMSE",np.sqrt(np.mean((cv-y)**2)))
    print("predicted drift range",np.quantile(pred-fit.x[0]-fit.x[1]*common,[0,.1,.5,.9,1]))
    saved[typ]=pred-fit.x[0]-fit.x[1]*common
np.savez("/work/drift_models.npz",**saved)
print("mean B by group",[B[ix].mean() for ix in [[0,1,5,6],[4,7,8],[2,3,9],[10,11]]])
for q in [.75,.85,.9,.95]:
    t=np.quantile(B,q,axis=1)
    print("B row quantile",q,t, "missing-unaffected",t[lost].mean()-t[[0,1,5,6]].mean(),"recipient-unaffected",t[[10,11]].mean()-t[[0,1,5,6]].mean())
