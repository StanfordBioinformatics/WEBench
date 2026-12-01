# WHY: Perform weight-only reduced-order factorization of rational matrix expressions derived from F,G,D and analytic input autocovariances; no GRU runs or behavior data are used.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
from pathlib import Path
script=r'''
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize
L=np.load("/work/linear_analysis.npz")
R=np.load("/work/reduction.npz")
COV=np.load("/work/law_covariance.npz")
f,g,U=R["f"],R["g"],R["U"]
weights=[]
for p in ("A","B"):
    n=len(L[p+"_N"])
    weights.extend([.25]*n+[.5]*n+[1.]*n+[2.]*4)
weights=np.array(weights)
C=weights[:,None]*(L["D"]@U)
P=COV["P"]
Q=solve_discrete_lyapunov(f.T,C.T@C)
Rc=np.linalg.cholesky((P+P.T)/2); Ro=np.linalg.cholesky((Q+Q.T)/2)
ub,s,vh=np.linalg.svd(Ro.T@Rc)
T=Rc@vh.T/np.sqrt(s)[None,:]
Ti=ub.T@Ro.T/np.sqrt(s)[:,None]
q=13
fr=Ti[:q]@f@T[:,:q]; gr=Ti[:q]@g
# Quadrature of rational matrix norms; these are weight matrices, not network activations.
N=1024
theta=np.arange(N//2+1)*2*np.pi/N
ww=np.full(len(theta),2/N); ww[[0,-1]]=1/N
zz=np.exp(-1j*theta)
spectra=np.zeros((len(theta),9,9))
spectra[:,:8,:8]=COV["cov"][0][None,:,:]
for k in range(1,49):
    spectra[:,:8,:8]+=2*np.cos(k*theta)[:,None,None]*COV["cov"][k]
spectra[:,8,8]=1.
# Separate DC term protects affine bias.
zz=np.r_[zz,1.+0j]; ww=np.r_[ww,1.]
spectra=np.concatenate([spectra,np.diag([0.]*8+[1.])[None,:,:]])
full=np.linalg.solve(np.eye(15)[None,:,:]-zz[:,None,None]*f[None,:,:],
                     np.broadcast_to(g,(len(zz),15,9)))
target=C[None,:,:]@full
full_energy=np.real(np.einsum("koi,kij,koj,k->",target.conj(),spectra,target,ww))
calls=0
best=[np.inf,None,None,None]
def evaluate(vec, keep=False):
    global calls
    a=vec[:q*q].reshape(q,q)
    b=vec[q*q:].reshape(q,9)
    ev,vr=np.linalg.eig(a)
    ix=np.argmax(abs(ev)); rho=abs(ev[ix])
    invvr=np.linalg.inv(vr)
    drho=np.real(np.conj(ev[ix])/rho*np.outer(invvr[ix],vr[:,ix]))
    penalty=1e5*max(0.,rho-.995)**2
    dp=2e5*max(0.,rho-.995)*drho
    if rho>1.05:
        return 1e6+penalty,np.r_[dp.ravel(),np.zeros(q*9)]
    inv=np.linalg.inv(np.eye(q)[None,:,:]-zz[:,None,None]*a[None,:,:])
    fac=inv@b
    cov=np.real(np.einsum("kai,kij,kbj,k->ab",fac,spectra,fac.conj(),ww))
    cross=np.real(np.einsum("koi,kij,kaj,k->oa",target,spectra,fac.conj(),ww))
    cr=np.linalg.solve(cov,cross.T).T
    err=cr[None,:,:]@fac-target
    es=(err@spectra)*ww[:,None,None]
    value=float(np.real(np.sum(err.conj()*es)))
    adj=(cr[None,:,:]@inv).conj().transpose(0,2,1)@es
    gradb=2*np.real(adj.sum(axis=0))
    grada=2*np.real(np.sum(zz.conj()[:,None,None]*(adj@fac.conj().transpose(0,2,1)),axis=0))
    calls+=1
    if rho<.995 and value<best[0]:
        best[:]=[value,a.copy(),b.copy(),cr.copy()]
    if keep:
        return value,cr,rho
    return value+penalty,np.r_[(grada+dp).ravel(),gradb.ravel()]
x=np.r_[fr.ravel(),gr.ravel()]
v0,grad=evaluate(x)
rng=np.random.default_rng(825)
direction=rng.normal(size=x.size); direction/=np.linalg.norm(direction)
eps=1e-6
fd=(evaluate(x+eps*direction)[0]-evaluate(x-eps*direction)[0])/(2*eps)
print("Weight norm energy",full_energy,"initial residual",v0,
      "gradient check",fd,float(grad@direction),flush=True)
np.savez("/work/law_initial_reduction.npz",fr=fr,gr=gr,C=evaluate(x,True)[1]/weights[:,None])
it=[0]
def callback(x):
    it[0]+=1
    if it[0]%25==0:
        val,_,rho=evaluate(x,True)
        print("iteration",it[0],"weight residual",val,"radius",rho,flush=True)
res=minimize(evaluate,x,jac=True,method="L-BFGS-B",callback=callback,
             options={"maxiter":350,"maxcor":30,"ftol":1e-13,"gtol":1e-8,"maxls":35})
val,a,b,cr=best
print("Optimization",res.message,"calls",calls,"best weight residual",val,
      "radius",max(abs(np.linalg.eigvals(a))),flush=True)
np.savez("/work/optimized_reduction.npz",fr=a,gr=b,C=cr/weights[:,None],
         weights=weights,residual=val,full_energy=full_energy)
'''
Path("/work/weight_reduce.py").write_text(script)
exec(compile(script,"/work/weight_reduce.py","exec"))
