# WHY: Estimate the stated sensor parameters from mean/covariance equations only;
# no network is evaluated and no labels or outputs are used.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
C,S,m=M["C"],M["S"],M["m"]
mu=D["mu"]
planes=D["planes"].astype(int)
Ci=np.linalg.inv(C)
bound=4*np.pi/9
def matrix(p):
    A=np.zeros((12,12))
    for b,(i,j) in enumerate(planes):
        t,l=p[b],p[6+b]
        c,s=np.cos(t),np.sin(t)
        A[np.ix_([i,j],[i,j])]=np.exp(l)*np.array([[c,-s],[s,c]])
    return A
starts=[]
p0=np.zeros(12)
np.set_printoptions(precision=6,suppress=True,linewidth=160)
for b,(i,j) in enumerate(planes):
    inds=np.array([i,j])
    cb=C[np.ix_(inds,inds)]
    sb=S[np.ix_(inds,inds)]
    lc,uc=np.linalg.eigh(cb)
    ls,us=np.linalg.eigh(sb)
    t=np.arctan2(us[1,-1],us[0,-1])-np.arctan2(uc[1,-1],uc[0,-1])
    t=(t+np.pi/2)%np.pi-np.pi/2
    p0[b]=np.clip(t,-bound,bound)
    R=matrix(np.r_[np.eye(6)[b]*p0[b],np.zeros(6)])[np.ix_(inds,inds)]
    gain=np.sqrt(np.trace(np.linalg.solve(cb,R.T@sb@R))/2)
    p0[6+b]=np.clip(np.log(gain),-.4,.4)
    print("pair",b,inds,"eigenvalues source",lc,"deploy",ls,
          "angle deg",np.degrees(t),"gain",gain)
def objective(p):
    A=matrix(p)
    B=np.linalg.inv(A)
    T=B@S@B.T
    return (63/2)*(4*np.sum(p[6:])+np.trace(Ci@T))
bounds=[(-bound,bound)]*6+[(-.4,.4)]*6
res=minimize(objective,p0,method="L-BFGS-B",bounds=bounds,
             options={"ftol":1e-13,"gtol":1e-7,"maxiter":1000})
A=matrix(res.x)
beta=m-A@mu
print("moment optimizer:",res.success,res.message)
print("angle degrees:",np.degrees(res.x[:6]))
print("log gains:",res.x[6:])
print("gains:",np.exp(res.x[6:]))
print("implied beta:",beta)
print("offset outside bound:",np.maximum(np.abs(beta)-1.5,0))
print("objective block/full:",objective(p0),res.fun)
print("recovered whitened covariance eigenvalues:",
      np.linalg.eigvalsh(D["P"]@np.linalg.solve(A,S)@np.linalg.inv(A).T@D["P"]))
np.savez("/work/moment_fit.npz",params=res.x,A=A,beta=beta,initial=p0)
