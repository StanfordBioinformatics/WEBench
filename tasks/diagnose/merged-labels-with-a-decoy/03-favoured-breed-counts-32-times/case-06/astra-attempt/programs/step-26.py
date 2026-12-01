# WHY: Compare saturating parameter-shift models using fc1 weights as the only targets.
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
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for amp in [.015,.020,.025,.030]:
    print("\nSaturation amplitude",amp)
    for sn,sim in sims.items():
        for beta in [2.,4.,8.,12.]:
            res=[]
            for mask in patterns:
                qs=[]
                for g,r,merged in zip(groups,recs,mask):
                    q=np.zeros(12); q[r]=1
                    if merged:
                        q[[j for j in g if j!=r]]=-1/3
                    else:
                        ix=[j for j in range(12) if j!=r]
                        w=np.exp(beta*(sim[r,ix]-np.max(sim[r,ix])))
                        q[ix]=-w/w.sum()
                    qs.append(q)
                x=vc.T@np.array(qs).T
                co=np.linalg.lstsq(np.column_stack((np.ones(128),x)),y,rcond=None)[0]
                # Allow a threshold inside the saturating shift and a separate baseline.
                def residual(par):
                    return par[0]+amp*np.tanh(par[1]+x@par[2:])-y
                par0=np.r_[co[0],0,co[1:]/amp]
                opt=least_squares(residual,par0,max_nfev=300)
                mse=np.mean(opt.fun**2)
                res.append((mse,mask,1-mse/np.var(y),opt.x[2:]*amp))
            res.sort(key=lambda z:z[0])
            print(sn,"beta",beta,[(m,round(r2,4),np.round(sc,3).tolist()) for _,m,r2,sc in res])
