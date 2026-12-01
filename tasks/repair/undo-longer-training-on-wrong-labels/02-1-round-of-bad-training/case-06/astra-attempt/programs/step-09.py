# WHY: Build a non-circular, weight-only per-unit drift indicator by removing the faulty label subspace from output-weight variance.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; n=128; M=D["mislabel_matrix"]
vs=[]
for grp,tgt in [([0,3,6],1),([7,8,10],2)]:
    v=np.zeros(12);v[grp]=-1/3;v[tgt]=1;v/=np.linalg.norm(v);vs.append(v)
V=np.stack(vs)
v=V.sum(0)/np.sqrt(2);q=v@B
L=np.eye(12)-np.ones((12,12))/12-V.T@V
Bperp=L@B
r=np.sqrt(np.sum(Bperp**2,axis=0)/9)
rc=r-r.mean()
slope=((q-q.mean())@rc)/(rc@rc)
print("perpendicular norm mean/std",r.mean(),r.std(),"q corr",np.corrcoef(q,r)[0,1],"q slope",slope)
print("cat and dog slopes",[(w@B@rc)/(rc@rc) for w in vs])
print("r quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
controls=[]
for grp in [[0,3,6],[7,8,10],[4,5,9,11]]:
    for k in range(1,len(grp)):
        w=np.zeros(12);w[grp[:k]]=1/k;w[grp[k]]=-1;w/=np.linalg.norm(w);controls.append(w)
print("control slopes",np.array(controls)@B@rc/(rc@rc))
# Fixed conservative shrinkage of the generic-weight slope.
f=np.clip(1+0.8*slope*rc/q.mean(),0.1,1.9);f/=f.mean()
shift=np.outer(V.mean(axis=0)*0, np.zeros(128)) # discarded placeholder, not a network evaluation
B0=B.copy()
for w in vs:
    B0-=np.outer(w,(w@B).mean()*f)
print("exposure multipliers quantiles",np.quantile(f,[0,.1,.25,.5,.75,.9,1]))
for w,src in zip(vs,[[0,3,6],[7,8,10]]):
    vals=B[src]-B[src].mean(0)
    source_sd=np.sqrt(np.sum(vals**2)/(len(src)-1)/128)
    qr=w@B0
    scale=np.sqrt(source_sd/qr.std())
    print("group contrast corrected mean/std",qr.mean(),qr.std(),"source sd",source_sd,"half-norm scale",scale)
# The incoming-layer reverse direction uses the midpoint-skewed output trajectory.
qe=q-0.75*q.mean()*f
T=D["conv6_w"].reshape(128,-1)
P=np.eye(n)-np.ones((n,n))/n
Bc=B0-B0.mean(0,keepdims=True)
G=Bc.T@(M.T-np.eye(12))@Bc
mask=~np.eye(n,dtype=bool)
for name,t in [("raw",T),("normed",T/np.linalg.norm(T,axis=1,keepdims=True)),
               ("spatial",D["conv6_w"].sum((2,3)))]:
    K=t@t.T
    X=np.column_stack([np.ones(mask.sum()),K[mask]])
    Pi=np.linalg.pinv(X)
    def fun(theta):
        al,be=theta
        Z=A-al*np.outer(qe,np.ones(n))-be*(G@A@P)
        gg=(Z.T@Z)[mask]
        res=gg-X@(Pi@gg)
        return np.mean(res**2)
    opt=minimize(fun,[.2,.05],bounds=[(0,.4),(-.2,.5)],method="L-BFGS-B",
                 options={"ftol":1e-15,"gtol":1e-10})
    print("trajectory Gram optimum",name,opt.x,opt.fun)
print("qe mean/std, correlations incoming and bias",qe.mean(),qe.std(),
      np.corrcoef(qe,A.mean(1))[0,1],np.corrcoef(qe,D["fc1_b"])[0,1])
np.savez("/work/drift_diagnostics.npz",V=V,f=f,q=q,qe=qe,B0=B0,r=r)
