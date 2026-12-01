# WHY: Construct candidates by finite weight-tensor compression and covariance-weighted affine factorization; no network is run or fitted to behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
import json, time

g=np.load("/work/grouped.npz")
U0=g["U"]; B0=g["B"]; H=g["H"]
J=np.linalg.cholesky(H)
Ji=np.linalg.inv(J)
Q0=U0@J
Q0/=np.linalg.norm(Q0,axis=1)[:,None]
# The objective is a sum of squared Frobenius discrepancies between
# tensors sum_i B[:,i] (Q[i])^{tensor 2l}, including order zero.
# Their inner products are computed algebraically via finite Gram polynomials.
coef=[1.0]
central=1.0
for l in range(1,17):
    if l>1:
        central*= (2*l-3)/(2*l-2)
    coef.append(central/(2*l*(2*l-1)))
coef=np.array(coef)
def kernel(x,deriv=False):
    x=np.clip(x,-1.,1.)
    z=x*x
    if not deriv:
        return np.polynomial.polynomial.polyval(z,coef)
    dc=np.arange(1,len(coef))*coef[1:]
    return 2*x*np.polynomial.polynomial.polyval(z,dc)
K0=kernel(Q0@Q0.T)
source_constant=np.sum((B0.T@B0)*K0)
ridge=1e-10
def solve_coeff(Q):
    K=kernel(Q@Q.T)
    Z=B0@kernel(Q0@Q.T)
    C=cho_solve(cho_factor(K+ridge*np.eye(len(Q)),lower=True,check_finite=False),
                Z.T,check_finite=False).T
    val=source_constant-np.sum(C*Z)
    return C,float(val)
def objective(raw):
    P=raw.reshape(-1,129)
    norms=np.linalg.norm(P,axis=1)
    Q=P/norms[:,None]
    C,val=solve_coeff(Q)
    grad=2*((C.T@C)*kernel(Q@Q.T,True))@Q
    grad-=2*((C.T@B0)*kernel(Q@Q0.T,True))@Q0
    grad=(grad-np.sum(grad*Q,axis=1)[:,None]*Q)/norms[:,None]
    return val,grad.ravel()

# Greedy pair merges scored only by the same tensor objective.
Q=Q0.copy(); B=B0.copy(); labels=g["labels"].tolist()
starts={}
merge_log=[]
kone=float(kernel(np.array(1.)))
while len(Q)>72:
    G=Q@Q.T
    ii,jj=np.tril_indices(len(Q),-1)
    rho=G[ii,jj]
    orient=np.where(rho>=0,1.,-1.)
    bi=B[:,ii].T; bj=B[:,jj].T
    ni=np.linalg.norm(bi,axis=1); nj=np.linalg.norm(bj,axis=1)
    # Search a small, fixed grid of convex row combinations, in weight space.
    best=np.full(len(ii),np.inf)
    best_t=np.zeros(len(ii)); best_c=np.zeros_like(bi)
    for base_t in np.linspace(0.,1.,21):
        t=np.full(len(ii),base_t)
        den=np.sqrt(t*t+(1-t)**2+2*t*(1-t)*abs(rho))
        ai=(t+(1-t)*abs(rho))/den
        aj=((1-t)+t*abs(rho))/den
        numerator=bi*kernel(ai)[:,None]+bj*kernel(aj)[:,None]
        const=(ni*ni+nj*nj)*kone+2*np.sum(bi*bj,axis=1)*kernel(rho)
        cost=const-np.sum(numerator*numerator,axis=1)/kone
        update=cost<best
        best[update]=cost[update]; best_t[update]=t[update]
        best_c[update]=numerator[update]/kone
    k=int(np.argmin(best)); i=int(ii[k]); j=int(jj[k]); t=best_t[k]
    v=t*Q[i]+(1-t)*orient[k]*Q[j]; v/=np.linalg.norm(v)
    new_label=f"({labels[i]}+{labels[j]})"
    merge_log.append((len(Q),new_label,float(best[k]),float(t)))
    mask=np.ones(len(Q),bool); mask[[i,j]]=False
    Q=np.vstack([Q[mask],v])
    B=np.column_stack([B[:,mask],best_c[k]])
    labels=[lab for idx,lab in enumerate(labels) if mask[idx]]+[new_label]
    if len(Q)<=75: starts[len(Q)]=(Q.copy(),labels.copy())
print("weight-tensor merge log:",merge_log)

S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
pos=g["pos"]; dead=g["dead"]
L=.5*A@S+.5*A[:,pos]@S[pos]-.5*A[:,dead]@S[dead]
constant=W["src_c"]+.5*A@b+.5*A[:,pos]@b[pos]-.5*A[:,dead]@b[dead]
mom=np.load("/work/moments.npz"); cov=mom["cov"]; mu=mom["mu"]
R=np.linalg.cholesky(cov)
Ri=np.linalg.inv(R)
ul,sl,vhl=np.linalg.svd(L@R,full_matrices=False)
lo=W["box_lo"]; hi=W["box_hi"]
def write_candidate(Q,C,r,name):
    T=Q@Ji
    Vl=vhl[:r]@Ri
    Cl=ul[:,:r]*sl[:r][None,:]
    La=Cl@Vl
    lower=np.maximum(Vl,0)@lo+np.minimum(Vl,0)@hi
    dl=1.-lower
    ee=constant+(L-La)@mu-Cl@dl
    V=np.vstack([T[:,:128],Vl])
    d=np.concatenate([T[:,128],dl])
    CC=np.column_stack([C,Cl])
    assert V.shape==(84,128) and CC.shape==(12,84)
    path=f"/work/{name}.npz"
    np.savez(path,V=V.astype(np.float64),d=d.astype(np.float64),
             C=CC.astype(np.float64),e=ee.astype(np.float64))
    return path
manifest=[]
for r in [9,10,11,12]:
    n=84-r
    start, labs=starts[n]
    C,val=solve_coeff(start)
    path=write_candidate(start,C,r,f"tensor_merge_r{r}")
    manifest.append({"path":path,"rank":r,"kind":"merge","tensor_objective":val})
    tic=time.time()
    result=minimize(objective,start.ravel(),jac=True,method="L-BFGS-B",
                    options={"maxiter":1200,"ftol":1e-13,"gtol":2e-8,"maxcor":20,"maxls":30})
    Q=result.x.reshape(n,129)
    Q/=np.linalg.norm(Q,axis=1)[:,None]
    C,val=solve_coeff(Q)
    path=write_candidate(Q,C,r,f"tensor_opt_r{r}")
    manifest.append({"path":path,"rank":r,"kind":"optimized","tensor_objective":val,
                     "iterations":int(result.nit),"message":str(result.message)})
    np.savez(f"/work/tensor_details_r{r}.npz",Q=Q,C=C,initial=start)
    print(r,"tensor-only objectives",manifest[-2]["tensor_objective"],val,
          "iterations",result.nit,"seconds",round(time.time()-tic,2))
with open("/work/candidates.json","w") as f: json.dump(manifest,f,indent=2)
# Provide explicit files for future EXECUTE calls; merely copying supplied inputs.
np.save("/work/probe16.npy",W["calibration"][:16])
print("built candidates:",[m["path"] for m in manifest])
print("affine discarded covariance norm /sqrt(12):",
      {r:float(np.linalg.norm(sl[r:])/np.sqrt(12)) for r in [9,10,11,12]})
