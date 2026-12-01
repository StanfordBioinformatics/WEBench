# WHY: Cross-validate parameter-to-parameter mechanism models across hidden-neuron coordinates.
# All fitted targets and predictors are functions of supplied weights only.
import numpy as np
from scipy.optimize import least_squares
from itertools import product
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
vc=v-v.mean(axis=1,keepdims=True)
y=f.mean(axis=1)
groups=[[0,1,5,11],[2,3,7,8],[4,6,9,10]]
recs=[11,2,4]
sims={"fc2":np.corrcoef(vc),
      "head product":np.corrcoef(vc@(f-f.mean(axis=1,keepdims=True)))}
patterns=[m for m in product([0,1],repeat=3) if any(m)]
z=np.column_stack((np.linalg.norm(f-f.mean(axis=1,keepdims=True),axis=1),
                   np.linalg.norm(vc,axis=0)))
z=(z-z.mean(axis=0))/z.std(axis=0)
folds=np.array_split(np.random.default_rng(29382).permutation(128),8)
def fit(x,zz,yy):
    ns=zz.shape[1]
    xx=np.column_stack((np.ones(len(yy)),x,zz))
    lin=np.linalg.lstsq(xx,yy,rcond=None)[0]
    p0=np.r_[np.clip(lin[0],-.05,.05),.015,0,np.clip(lin[1:4]/.015,.001,90),lin[4:]]
    lo=np.r_[-.06,.008,-3,np.zeros(3),np.full(ns,-.06)]
    hi=np.r_[.06,.04,3,np.full(3,100.),np.full(ns,.06)]
    p0=np.clip(p0,lo+1e-8,hi-1e-8)
    def pred(p):
        return p[0]+p[1]*np.tanh(p[2]+x@p[3:6])+(zz@p[6:] if ns else 0)
    opt=least_squares(lambda p:pred(p)-yy,p0,bounds=(lo,hi),max_nfev=400)
    return opt.x, np.mean(opt.fun**2)
records=[]
for ns in [0,2]:
    zz=z[:,:ns]
    for sn,sim in sims.items():
        for beta in [2.,4.,8.]:
            res=[]
            for mask in patterns:
                qs=[]
                for g,r,merged in zip(groups,recs,mask):
                    q=np.zeros(12);q[r]=1
                    if merged:
                        q[[j for j in g if j!=r]]=-1/3
                    else:
                        ix=[j for j in range(12) if j!=r]
                        ww=np.exp(beta*(sim[r,ix]-np.max(sim[r,ix])))
                        q[ix]=-ww/ww.sum()
                    qs.append(q)
                x=vc.T@np.array(qs).T
                par,mse=fit(x,zz,y)
                cv=0
                for test in folds:
                    train=np.setdiff1d(np.arange(128),test)
                    pp,_=fit(x[train],zz[train],y[train])
                    yp=pp[0]+pp[1]*np.tanh(pp[2]+x[test]@pp[3:6])
                    if ns: yp+=zz[test]@pp[6:]
                    cv+=np.sum((yp-y[test])**2)/128
                res.append((cv,mask,1-mse/np.var(y),par[1],par[2]))
                records.append([ns,sn,beta,mask,cv,mse,par.tolist()])
            res.sort()
            print("nuisance",ns,sn,"beta",beta)
            print([(m,round(cv,7),round(r2,4),round(a,4),round(th,3)) for cv,m,r2,a,th in res])
import json
with open("/work/weight_model_comparison.json","w") as out:
    json.dump(records,out)
