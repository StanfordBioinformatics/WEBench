# WHY: Compare repair-model complexity using held-out weight-Gram entries, never network inputs or outputs.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz"); di=np.load("/work/weight_diagnostics.npz")
r=np.load("/work/refined_weight_inverse.npz"); nd=np.load("/work/nonuniform_output_diagnostic.npz")
A=z["fc1_w"]; B=z["fc2_w"]; K=z["conv6_w"].reshape(128,-1)
delta=di["first_layer_displacement"]; D=r["D"]; F=r["F"]
recv=np.array([11,11,10,10,10,11]); donors=np.array([2,3,4,7,8,9])
def G(X,center=True):
    if center:X=X-X.mean(1,keepdims=True)
    gg=X@X.T; dn=np.sqrt(np.maximum(np.diag(gg),1e-20))
    return gg/np.outer(dn,dn)
def corr_sub(g,h,ids):
    m=~np.eye(len(ids),dtype=bool)
    x=g[np.ix_(ids,ids)][m]; y=h[np.ix_(ids,ids)][m]
    return np.corrcoef(x,y)[0,1]
target=G(K)
At=nd["fc1_w"]; rr=nd["row_mean"]; dd=nd["drift"]; targetB=G(At)
rng=np.random.default_rng(421)
ar={k:[] for k in ["common","groups","individual"]}
br={k:[] for k in ["constant","row-mean","row-mean+drift"]}
ap={k:[] for k in ar}; bp={k:[] for k in br}
for split in range(16):
    perm=rng.permutation(128); train=perm[:80]; test=perm[80:]
    for mode in ar:
        def amat(p):
            t=np.full(6,p[1]) if mode=="common" else (np.where(recv==10,p[1],p[2]) if mode=="groups" else p[1:])
            return A-p[0]*delta[:,None]+(D*t[None,:])@F
        init={"common":[1,.3],"groups":[1,.22,.4],"individual":[1]+[.3]*6}[mode]
        op=minimize(lambda p:-corr_sub(target,G(amat(p).T),train),init,
                    bounds=[(.5,1.5)]+[(0,.9)]*(len(init)-1),method="L-BFGS-B",
                    options={"maxiter":150})
        ap[mode].append(op.x)
        ar[mode].append(corr_sub(target,G(amat(op.x).T),test))
    for mode in br:
        free={"constant":[0,1],"row-mean":[0,1,2,3],"row-mean+drift":list(range(6))}[mode]
        def expand(x):
            p=np.zeros(6);p[free]=x;return p
        def bmat(x):
            p=expand(x); Bt=B.copy()
            Bt[donors]+=p[0]+p[2]*rr+p[4]*dd
            Bt[[10,11]]-=p[1]+p[3]*rr+p[5]*dd
            return Bt
        def cons(x):
            p=expand(x);return p[0]+p[2]*rr+p[4]*dd
        bounds=[(0,.06),(0,.07),(-2,2),(-2,2),(-2,2),(-2,2)]
        init=np.array([.024,.016,0,0,0,0])[free]
        op=minimize(lambda x:-corr_sub(targetB,G(bmat(x).T),train),init,method="SLSQP",
                    bounds=[bounds[i] for i in free],constraints=[{"type":"ineq","fun":cons}],
                    options={"ftol":1e-8,"maxiter":150})
        bp[mode].append(expand(op.x))
        br[mode].append(corr_sub(targetB,G(bmat(op.x).T),test))
np.set_printoptions(precision=5,suppress=True)
for name, results, pars in [("fc1",ar,ap),("fc2",br,bp)]:
    for mode in results:
        v=np.array(results[mode]); p=np.array(pars[mode])
        print(name,mode,"held-out weight correlation mean/std",v.mean(),v.std(),
              "parameter mean",p.mean(0),"parameter std",p.std(0))
    baseline=np.array(next(iter(results.values())))
    for mode in list(results)[1:]:
        diff=np.array(results[mode])-baseline
        print(name,mode,"paired improvement mean/std",diff.mean(),diff.std(),"positive splits",np.sum(diff>0))
np.savez("/work/weight_split_diagnostics.npz",
         **{"A_"+k:np.array(v) for k,v in ap.items()},
         **{"B_"+k:np.array(v) for k,v in bp.items()})
