# WHY: Estimate a nonnegative parameter-drift model from head-weight distributions only.
import numpy as np
from scipy.optimize import differential_evolution, minimize
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
D=np.load("/work/label_subspaces.npz")["D"]
a=A.mean(1); c=D@B; m=c.mean(0)
cc=c-c.mean(1,keepdims=True)
P=np.eye(3)-np.ones((3,3))/3
v0=np.trace(P@(cc@cc.T/128))/6

def decode(par):
    k,s,t=par
    x=a-k*m
    active=x>t
    den=1-k*s
    a0=np.where(active,(x-k*s*t)/den,x)
    delta=s*np.maximum(a0-t,0)
    m0=m-delta
    return a0,m0,delta,active

def objective(par, vv=v0):
    k,s,t=par
    if k*s>=.92: return 1e8+1e8*(k*s-.92)
    a0,m0,delta,active=decode(par)
    var=np.var(a0)
    if var<1e-10: return 1e8
    return len(a)*(.5*np.log(var)+.5)+.5*np.sum(m0*m0)/vv+active.sum()*np.log(1-k*s)

bounds=[(0,.65),(.01,7),(-.08,.025)]
res=differential_evolution(objective,bounds,seed=73,popsize=20,maxiter=400,tol=1e-10,polish=True,workers=1)
print("hinge model NLL, k/s/threshold:",res.fun,res.x)
a0,m0,delta,active=decode(res.x)
print("latent a mean/std",a0.mean(),a0.std(),"latent m mean/std",m0.mean(),m0.std(),"target",np.sqrt(v0))
print("latent correlation",np.corrcoef(a0,m0)[0,1],"active coordinates",active.sum())
print("delta quantiles",np.quantile(delta,[0,.1,.25,.5,.75,.9,1]))
print("fc1 delta Frobenius",np.linalg.norm(res.x[0]*m0)*np.sqrt(129))
print("best fits with fixed first-layer coefficient:")
for k in [0,.05,.1,.15,.2,.25,.3,.35,.4]:
    rr=differential_evolution(lambda p: objective([k,*p]),[(.01,min(7,.919/max(k,.001))),(-.08,.025)],seed=17,popsize=10,maxiter=120,tol=1e-8)
    aa,mm,dd,act=decode([k,*rr.x])
    print(k,round(rr.fun,4),np.round(rr.x,5),"delta mean",round(dd.mean(),5),"a0std",round(aa.std(),5),"m0std",round(mm.std(),5))
np.savez("/work/drift_model.npz",params=res.x,a0=a0,m0=m0,delta=delta,variance=v0)
