# WHY: Compare analytic preprocessing designs using covariance reconstruction error only; no readings are passed through a network.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys, numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from calibration import Calibration
M=Calibration()
D=np.load("/work/source_arrays.npz")
C=np.load("/work/moment_stats.npz")["C"]
mu,P=D["mu"],D["P"]; planes=D["planes"].astype(int)
p=np.concatenate([np.load(f"/work/posterior_{s}.npz")["parameters"] for s in [37019,78107]])
N=len(p)
A=np.zeros((N,12,12)); beta=np.zeros((N,12))
for k,(i,j) in enumerate(planes):
    c=np.exp(p[:,k,1])*np.cos(p[:,k,0]); s=np.exp(p[:,k,1])*np.sin(p[:,k,0])
    A[:,i,i]=c; A[:,j,j]=c; A[:,i,j]=-s; A[:,j,i]=s
    beta[:,i]=p[:,k,2]; beta[:,j]=p[:,k,3]
centers=A@mu+beta
def point_design(q):
    a=np.zeros((12,12)); b=np.zeros(12)
    for k,(i,j) in enumerate(planes):
        t,h,bi,bj=q[k]
        a[np.ix_([i,j],[i,j])]=np.exp(h)*np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        b[i]=bi; b[j]=bj
    return a@mu+b,P@np.linalg.inv(a)
idx=np.argmin(M.energy(p))
res=minimize(lambda v:M.energy(v.reshape(1,6,4))[0],p[idx].ravel(),
             method="L-BFGS-B",bounds=list(zip(np.tile(M.lo,6),np.tile(M.hi,6))),
             options={"maxiter":2000,"ftol":1e-13,"gtol":1e-7})
mode=res.x.reshape(6,4)
print("Moment-likelihood mode optimizer:",res.success,res.message)
print("Mode angle(deg), log-gain, offsets:")
q=mode.copy();q[:,0]*=180/np.pi;print(q)
summary=np.load("/work/calibration_summary.npz")
designs={"affine_mmse":(summary["center"],summary["Pnew"]),
         "parameter_mean":point_design(p.mean(0)),
         "parameter_median":point_design(np.median(p,axis=0)),
         "moment_mode":point_design(mode)}
for name,(center,prep) in designs.items():
    T=prep@A
    error=T-P
    offset=(centers-center)@prep.T
    risk=np.einsum("nab,bc,nac->n",error,C,error)+np.sum(offset**2,axis=1)
    cross=np.einsum("nab,bc,ac->n",T,C,P)
    variance=np.einsum("nab,bc,nac->n",T,C,T)+np.sum(offset**2,axis=1)
    scale_free_risk=12-cross**2/variance
    print(name)
    print("  reconstruction risk mean and 1/5/50 percentiles:",risk.mean(),np.percentile(risk,[1,5,50]))
    print("  scale-free risk mean and 1/5/50 percentiles:",scale_free_risk.mean(),np.percentile(scale_free_risk,[1,5,50]))
    ans={k:np.array(D[k],dtype=np.float64,copy=True) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
    ans["mu"]=center.astype(np.float64);ans["P"]=prep.astype(np.float64)
    np.savez(f"/work/{name}.npz",**ans)
np.savez("/work/calibration_point_estimates.npz",mean=p.mean(0),median=np.median(p,axis=0),mode=mode)
