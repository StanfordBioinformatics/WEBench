# WHY: Compare two explicit weight-drift models using weight likelihood only; no network is evaluated.
import numpy as np
from scipy.special import expit
from scipy.optimize import differential_evolution, minimize
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
D=np.load("/work/label_subspaces.npz")["D"]
a=A.mean(1); m=(D@B).mean(0)
old=np.load("/work/drift_model.npz"); v0=float(old["variance"])

def decode(p):
    k,s,t,w=p
    x=a-k*m
    a0=x.copy()
    for _ in range(20):
        z=(a0-t)/w
        delta=s*w*np.logaddexp(0,z)
        jac=1-k*s*expit(z)
        step=(a0-k*delta-x)/jac
        a0-=step
        if np.max(np.abs(step))<1e-12: break
    z=(a0-t)/w
    delta=s*w*np.logaddexp(0,z)
    m0=m-delta
    jac=1-k*s*expit(z)
    return a0,m0,delta,jac
def obj(p):
    k,s,t,w=p
    if k*s>=.92:return 1e8+1e8*(k*s-.92)
    aa,mm,dd,jj=decode(p)
    var=np.var(aa)
    if var<1e-10 or np.any(jj<=0):return 1e8
    return len(a)*(.5*np.log(var)+.5)+.5*np.sum(mm*mm)/v0+np.log(jj).sum()
bounds=[(0,.4),(.05,5),(-.07,.02),(.0001,.04)]
rr=differential_evolution(obj,bounds,seed=31,popsize=15,maxiter=200,tol=1e-8,workers=1)
aa,mm,dd,jj=decode(rr.x)
print("smooth model NLL, k/s/threshold/width:",rr.fun,rr.x)
print("delta mean/quantiles",dd.mean(),np.quantile(dd,[0,.1,.25,.5,.75,.9,1]))
print("change from hinge delta norm/max",np.linalg.norm(dd-old["delta"]),np.max(np.abs(dd-old["delta"])))
print("latent residual mean/std/correlation",mm.mean(),mm.std(),np.corrcoef(aa,mm)[0,1])
print("smooth-minus-hinge BIC:",2*(rr.fun-(-398.51564341340713))+np.log(128))
print("hinge residuals by inferred original first-layer row mean:")
ixs=np.array_split(np.argsort(old["a0"]),8)
for ix in ixs:
    print(np.round([old["a0"][ix].mean(),old["m0"][ix].mean(),old["m0"][ix].std()],5))
np.savez("/work/smooth_drift_model.npz",params=rr.x,a0=aa,m0=mm,delta=dd,objective=rr.fun)
