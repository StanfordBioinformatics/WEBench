# WHY: Estimate the stated sensor transformation by moment likelihood, not by classifier behavior.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/evidence.npz"); N=np.load("/work/source.npz")
C=D["C"]; S=D["cov"]; m=D["mean"]; mu=N["mu"]
pairs=D["planes"].astype(int); n=len(D["X"])
K=np.linalg.inv(C); lim=4*np.pi/9
J=np.array([[0.,-1.],[1.,0.]])
def mat(t):
    A=np.zeros((12,12))
    for b,ix in enumerate(pairs):
        c,s=np.cos(t[b]),np.sin(t[b])
        A[np.ix_(ix,ix)]=np.exp(t[b+6])*np.array([[c,-s],[s,c]])
    return A
init=np.zeros(12)
for b,ix in enumerate(pairs):
    cb=C[np.ix_(ix,ix)]; sb=S[np.ix_(ix,ix)]
    ev,U=np.linalg.eigh(cb); fv,V=np.linalg.eigh(sb)
    theta=np.arctan2(V[1,-1],V[0,-1])-np.arctan2(U[1,-1],U[0,-1])
    theta=(theta+np.pi/2)%np.pi-np.pi/2
    theta=np.clip(theta,-lim,lim)
    c,s=np.cos(theta),np.sin(theta); R=np.array([[c,-s],[s,c]])
    lg=.5*np.log(np.trace(np.linalg.solve(cb,R.T@sb@R))/2)
    init[b]=theta; init[b+6]=np.clip(lg,-.4,.4)
    print("pair",b,ix,"eigenvalues",ev,"deploy",fv,
          "angle deg",theta*180/np.pi,"log gain",lg,
          "angle SE deg",np.sqrt(ev[0]*ev[1]/n)/(ev[1]-ev[0])*180/np.pi)
def obj(t):
    B=np.linalg.inv(mat(t))
    return n/2*(4*t[6:].sum()+np.trace(K@B@S@B.T))
bounds=[(-lim,lim)]*6+[(-.4,.4)]*6
res=minimize(obj,init,method="L-BFGS-B",bounds=bounds,
             options={"ftol":1e-13,"gtol":1e-7,"maxiter":1000})
A=mat(res.x); beta=m-A@mu
def joint(t):
    A=mat(t[:12]); B=np.linalg.inv(A)
    d=m-A@mu-t[12:]
    return n/2*(4*t[6:12].sum()+np.trace(K@B@(S+np.outer(d,d))@B.T))
res2=minimize(joint,np.r_[res.x,np.clip(beta,-1.5,1.5)],
              method="L-BFGS-B",bounds=bounds+[(-1.5,1.5)]*12,
              options={"ftol":1e-13,"gtol":1e-7,"maxiter":2000})
np.set_printoptions(precision=6,suppress=True)
print("independent pair init:",init)
print("cov fit:",res.success,res.fun,res.message)
print("angles (degrees)",res.x[:6]*180/np.pi)
print("log gains",res.x[6:])
print("unbounded beta",beta)
print("joint fit:",res2.success,res2.fun,res2.message)
print("joint angles (degrees)",res2.x[:6]*180/np.pi)
print("joint log gains",res2.x[6:12])
print("joint beta",res2.x[12:])
print("mean bound adjustments",mat(res2.x[:12])@mu+res2.x[12:]-m)
np.savez("/work/moment_fits.npz",init=init,covfit=res.x,jointfit=res2.x)
