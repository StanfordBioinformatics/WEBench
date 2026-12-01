# WHY: Decide whether the final output edit needs additional shape parameters, using only held-out weight statistics.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz"); di=np.load("/work/weight_diagnostics.npz")
mc=np.load("/work/model_consistency.npz")
At=mc["A_1_24_0.5"]; B=z["fc2_w"]; delta=di["first_layer_displacement"]
donors=np.array([2,3,4,7,8,9]); dc=B-B.mean(1,keepdims=True)
rr=At.mean(1); rr-=rr.mean(); dd=delta-delta.mean()
def G(X,center=True):
    if center:X=X-X.mean(1,keepdims=True)
    gg=X@X.T; nn=np.sqrt(np.maximum(np.diag(gg),1e-20))
    return gg/np.outer(nn,nn)
target=G(At)
def corr(g,h,ids):
    m=~np.eye(len(ids),dtype=bool)
    return np.corrcoef(g[np.ix_(ids,ids)][m],h[np.ix_(ids,ids)][m])[0,1]
def out(p):
    a,c,kd,kr,ld,lr,s,m=p
    Bt=B.copy(); Bt[donors]=B[donors]+a+kd*rr+ld*dd+(s-1)*dc[donors]
    for receiver,group in [(10,[4,7,8]),(11,[2,3,9])]:
        Bt[receiver]=(dc[receiver]-m*s*dc[group].mean(0))/(1-m)+B[receiver].mean()-c-kr*rr-lr*dd
    return Bt
rng=np.random.default_rng(843)
results={False:[],True:[]}; pars={False:[],True:[]}
for split in range(20):
    inds=rng.permutation(128); train=inds[:80]; test=inds[80:]
    for shape in [False,True]:
        init=mc[f"Bpar_1_24_0.5_{shape}"].copy()
        bounds=[(0,.06),(0,.07),(-2,2),(-2,2),(-2,2),(-2,2),(.8,1.4),(-.3,.4)]
        if not shape:bounds[-2:]=[(1,1),(0,0)]
        op=minimize(lambda p:-corr(target,G(out(p).T),train),init,method="SLSQP",
                    bounds=bounds,constraints=[{"type":"ineq","fun":lambda p:(out(p)-B)[donors].ravel()}],
                    options={"ftol":1e-8,"maxiter":250})
        pars[shape].append(op.x)
        results[shape].append(corr(target,G(out(op.x).T),test))
np.set_printoptions(precision=6,suppress=True)
for shape in [False,True]:
    pp=np.array(pars[shape]); rrtest=np.array(results[shape])
    print("extra shape",shape,"held-out weight corr mean/std",rrtest.mean(),rrtest.std())
    print("parameter mean",pp.mean(0),"std",pp.std(0))
diff=np.array(results[True])-np.array(results[False])
print("shape extra paired improvement mean/std",diff.mean(),diff.std(),"positive splits",np.sum(diff>0))
np.savez("/work/final_output_weight_cv.npz",plain=np.array(pars[False]),shape=np.array(pars[True]),
         scores_plain=np.array(results[False]),scores_shape=np.array(results[True]))
