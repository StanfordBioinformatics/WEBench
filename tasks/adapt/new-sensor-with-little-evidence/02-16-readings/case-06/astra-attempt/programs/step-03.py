# WHY: Estimate bounded sensor parameters from moment likelihoods, and save
# reusable statistical-inference code. No classifier behavior is computed.
import numpy as np
from scipy.optimize import minimize
from pathlib import Path

code = r'''
import numpy as np
from scipy.special import ndtr, ndtri
D=np.load("/work/source.npz")
ST=np.load("/work/stats.npz")
mu=D["mu"]; C=ST["C"]; K=D["P"]@D["P"]
S=ST["S"]; m=ST["mean"]; n=int(ST["n"])
planes=D["planes"].astype(int)
lim=4*np.pi/9
J=np.array([[0.,-1.],[1.,0.]])
def matrices(q):
    A=np.zeros((12,12)); T=np.zeros((12,12))
    for b,ix in enumerate(planes):
        t,l=q[b],q[6+b]
        co,si=np.cos(t),np.sin(t)
        R=np.array([[co,-si],[si,co]])
        A[np.ix_(ix,ix)]=np.exp(l)*R
        T[np.ix_(ix,ix)]=np.exp(-l)*R.T
    return A,T
def joint_obj(p,grad=True):
    q=p[:12]; beta=p[12:]
    A,T=matrices(q)
    v=m-beta
    d=T@v-mu
    B=(n-1)*S
    ll=-2*n*np.sum(q[6:])-0.5*(np.sum((K@T@B)*T)+n*(d@K@d))
    if not grad: return -ll
    GT=-K@T@B-n*np.outer(K@d,v)
    g=np.zeros(24)
    for b,ix in enumerate(planes):
        Tb=T[np.ix_(ix,ix)]; Gb=GT[np.ix_(ix,ix)]
        g[b]=np.sum(Gb*(-J@Tb))
        g[6+b]=-2*n-np.sum(Gb*Tb)
    g[12:]=n*T.T@K@d
    return -ll,-g
def cov_obj(q):
    A,T=matrices(q)
    return 2*(n-1)*np.sum(q[6:])+0.5*(n-1)*np.sum((K@T@S)*T)
'''
Path("/work/inference.py").write_text(code)
exec(code)
q0=np.zeros(12)
for b,ix in enumerate(planes):
    e,U=np.linalg.eigh(C[np.ix_(ix,ix)])
    f,V=np.linalg.eigh(S[np.ix_(ix,ix)])
    t=np.arctan2(V[1,-1],V[0,-1])-np.arctan2(U[1,-1],U[0,-1])
    q0[b]=np.clip((t+np.pi/2)%np.pi-np.pi/2,-lim,lim)
    q0[6+b]=np.clip(.5*np.log(np.mean(f/e)),-.4,.4)
bounds=[(-lim,lim)]*6+[(-.4,.4)]*6
r0=minimize(cov_obj,q0,method="L-BFGS-B",bounds=bounds,
            options={"maxiter":1000,"ftol":1e-12,"gtol":1e-8})
A,T=matrices(r0.x)
p0=np.r_[r0.x,np.clip(m-A@mu,-1.5,1.5)]
bounds+= [(-1.5,1.5)]*12
rng=np.random.default_rng(517)
results=[]
for i in range(12):
    start=p0.copy()
    if i:
        start[:6]=rng.uniform(-lim,lim,6)
        start[6:12]=rng.uniform(-.4,.4,6)
    r=minimize(joint_obj,start,jac=True,method="L-BFGS-B",bounds=bounds,
               options={"maxiter":1200,"ftol":1e-12,"gtol":1e-7})
    results.append(r)
r=min(results,key=lambda v:v.fun)
np.set_printoptions(precision=5,suppress=True)
print("covariance-only angles degrees",r0.x[:6]*180/np.pi)
print("covariance-only gains",np.exp(r0.x[6:]))
print("joint optimum:",r.fun,r.success)
print("joint angles degrees",r.x[:6]*180/np.pi)
print("joint gains",np.exp(r.x[6:12]))
print("joint offsets",r.x[12:])
print("multistart objective values",sorted(x.fun for x in results))
# Verify the moment objective's analytic gradient by finite differences.
from scipy.optimize._numdiff import approx_derivative
p=p0*.9
f,g=joint_obj(p)
gn=approx_derivative(lambda v:joint_obj(v,False),p).ravel()
print("moment-gradient maximum discrepancy",np.max(np.abs(g-gn)))
np.savez("/work/point_estimates.npz",joint=r.x,covariance=r0.x)
