# WHY: Optimize a quadratic objective made solely from weight tensors, under exact DC and spectral-norm constraints.
import numpy as np
from scipy.linalg import null_space, solve_triangular
from scipy.optimize import minimize
s=np.load("/work/projection_state.npz")
m=np.load("/work/composition_metrics.npz")
z=np.load("/work/source_weights.npz")
wc,base,A,colvar=s["wc"],s["base"],s["A"],s["colvar"]
idx=m["idx"]
H=.65*m["Hlocal"]+.35*m["Hcomp"]
Htt=H[:,idx][:,:,idx]
Hts=H[:,idx,:]
src=wc.transpose(1,0,2).reshape(3,480)
rhs=np.einsum("cij,cj->ci",Hts,src)
ref=float(np.einsum("ci,cij,cj,c->",src,H,src,colvar))
Ns=[]
for c in range(3):
    L=np.linalg.cholesky(colvar[c]*A[c])
    a=solve_triangular(L,np.ones(9),lower=True)
    U=null_space(a[None,:])
    N=solve_triangular(L.T,U,lower=False)
    Ns.append(N)
N=np.array(Ns)
radius=np.sqrt(s["Es"]-s["Eb"])
start=np.empty((32,3,8))
for c in range(3):
    start[:,c,:]=(s["normed"][:,c,:]-base[:,c,:])@(colvar[c]*A[c])@N[c]
start=start.reshape(32,24)
def unpack(y):
    y=y.reshape(32,24)
    length=np.linalg.norm(y,axis=1)
    unit=y/length[:,None]
    zz=radius[:,None]*unit
    t=base+np.einsum("ocj,cij->oci",zz.reshape(32,3,8),N)
    return t,unit,length
def objective(y):
    t,unit,length=unpack(y)
    flat=t.transpose(1,0,2).reshape(3,288)
    hf=np.einsum("cij,cj->ci",Htt,flat)
    loss=np.einsum("ci,ci,c->",flat,hf-2*rhs,colvar)/ref
    gw=(2*colvar[:,None]*(hf-rhs)/ref).reshape(3,32,9).transpose(1,0,2)
    gz=np.einsum("oci,cij->ocj",gw,N).reshape(32,24)
    gy=(radius/length)[:,None]*(gz-unit*np.sum(gz*unit,axis=1)[:,None])
    return float(loss),gy.ravel()
initial=objective(start.ravel())[0]
res=minimize(objective,start.ravel(),jac=True,method="L-BFGS-B",
             options={"maxiter":500,"ftol":1e-13,"gtol":1e-9,"maxls":40})
t,_,_=unpack(res.x)
print("optimizer",res.success,res.message,"iterations",res.nit)
print("relative blended squared error before/after",initial+1,res.fun+1)
print("maximum DC error",float(np.max(np.abs(t.sum(-1)-wc.sum(-1)))))
Et=np.einsum("oci,cij,ocj,c->o",t,A,t,colvar)
print("maximum relative spectral-energy error",float(np.max(np.abs(Et/s["Es"]-1))))
C=s["C"];keep=s["keep"]
cross=np.einsum("oci,cij,ocj,c->o",t,C[:,keep,:],wc,colvar)
print("per-filter spectral cosines",np.round(cross/np.sqrt(Et*s["Es"]),4))
for name,u in [("independent",s["normed"]),("coupled",t)]:
    embedded=np.zeros_like(wc);embedded[:,:,keep]=u
    delta=(embedded-wc).transpose(1,0,2).reshape(3,480)
    vals=[]
    for hh in [m["Hlocal"],m["Hcomp"],H]:
        err=np.einsum("ci,cij,cj,c->",delta,hh,delta,colvar)
        rr=np.einsum("ci,cij,cj,c->",src,hh,src,colvar)
        vals.append(err/rr)
    print(name,"local/composed/blended error",np.round(vals,6))
    G=np.einsum("oci,cij,pcj,c->op",u,A,u,colvar)
    Gs=np.einsum("oci,cij,pcj,c->op",wc,C,wc,colvar)
    print(name,"relative spectral Gram error",float(np.linalg.norm(G-Gs)/np.linalg.norm(Gs)))
out=np.einsum("ac,oauv->ocuv",s["rgb"],t.reshape(32,3,3,3))
np.savez("/work/projection_coupled.npz",conv1_w=out.astype(np.float64),conv1_b=z["conv1_b"].astype(np.float64))
np.savez("/work/coupled_state.npz",weights=t,objective=res.fun+1)
