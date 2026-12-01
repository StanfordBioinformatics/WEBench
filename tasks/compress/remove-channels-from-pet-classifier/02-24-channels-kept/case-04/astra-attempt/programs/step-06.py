# WHY: Refine the weight-tensor factorization, including bounded convolution thresholds; optimization still uses no network behavior or examples.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code=r'''
import sys, time
sys.path.insert(0,"/work")
import factorize_weights as base
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import ndtr,eval_hermitenorm,factorial
from scipy.optimize import minimize
X=base.X; G=base.G; H=base.H; V=base.V
degrees=np.arange(1,25)
def coeff(t,derivative=False):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    if derivative:
        return np.array([phi if n==1 else phi*eval_hermitenorm(n-1,-t)/np.sqrt(factorial(n)) for n in degrees])
    return np.array([ndtr(t) if n==1 else phi*eval_hermitenorm(n-2,-t)/np.sqrt(factorial(n)) for n in degrees])
qs=coeff(base.threshold)
VG=V.T@H@V
source_parts=np.array([np.sum(VG*np.outer(q,q)*G**n) for n,q in zip(degrees,qs)])
source_norm=source_parts.sum()
ridge=1e-5
def evaluate(p,details=False,fixed=False):
    P=p[:24*128].reshape(24,128)
    t=np.full(24,base.tc) if fixed else p[24*128:]
    norms=np.linalg.norm(P,axis=1,keepdims=True)
    C=P/norms
    R=X@C.T; S=C@C.T
    qc=coeff(t); dq=coeff(t,True)
    Ksc=np.zeros_like(R); Kcc=np.zeros_like(S)
    dsc=np.zeros_like(R); dcc=np.zeros_like(S)
    powersR=[]; powersS=[]
    for n,q,r in zip(degrees,qs,qc):
        Rn=R**n; Sn=S**n
        powersR.append(Rn); powersS.append(Sn)
        Ksc+=q[:,None]*r[None,:]*Rn
        Kcc+=np.outer(r,r)*Sn
        dsc+=n*q[:,None]*r[None,:]*R**(n-1)
        dcc+=n*np.outer(r,r)*S**(n-1)
    factor=cho_factor(Kcc+ridge*np.eye(24),lower=True,check_finite=False)
    D=cho_solve(factor,(V@Ksc).T,check_finite=False).T
    DV=D.T@H@V; DD=D.T@H@D
    loss=source_norm-2*np.sum(DV.T*Ksc)+np.sum(DD*Kcc)+ridge*np.trace(DD)
    if details:
        parts=np.array([sp-2*np.sum(DV.T*(q[:,None]*r[None,:]*Rn))+np.sum(DD*(np.outer(r,r)*Sn))
                        for q,r,Rn,Sn,sp in zip(qs,qc,powersR,powersS,source_parts)])
        return loss/source_norm,C,D,t,parts
    grad=-2*(DV.T*dsc).T@X+2*(DD*dcc)@C
    grad=(grad-np.sum(grad*C,axis=1,keepdims=True)*C)/norms
    gt=np.zeros(24)
    if not fixed:
        for q,r,dr,Rn,Sn in zip(qs,qc,dq,powersR,powersS):
            gt+=-2*dr*np.sum(DV.T*q[:,None]*Rn,axis=0)+2*dr*((DD*Sn)@r)
        grad=np.concatenate((grad.ravel(),gt))
    return loss/source_norm,grad.ravel()/source_norm
if __name__=="__main__":
    print("source tensor energy",source_norm,"by degree",source_parts,flush=True)
    initial=np.load("/work/tensor_solution_12.npz")["C"]
    p=np.r_[initial.ravel(),np.full(24,base.tc)]
    f,g=evaluate(p)
    rng=np.random.default_rng(190)
    v=rng.normal(size=p.size); v/=np.linalg.norm(v)
    eps=1e-5
    fd=(evaluate(p+eps*v)[0]-evaluate(p-eps*v)[0])/(2*eps)
    print("gradient check",g@v,fd,flush=True)
    res=minimize(lambda p:evaluate(p,fixed=True),initial.ravel(),jac=True,method="L-BFGS-B",
                 options={"maxiter":1400,"ftol":1e-12,"gtol":1e-8,"maxcor":25})
    val,C,D,t,parts=evaluate(res.x,details=True,fixed=True)
    np.savez("/work/tensor24_fixed.npz",C=C,D=D,t=t,value=val,parts=parts)
    print("fixed threshold result",val,"iterations",res.nit,"first-six parts",parts[:6],flush=True)
    starts=[("fixed",C)]
    starts += [(str(seed),np.load(f"/work/tensor_solution_{seed}.npz")["C"]) for seed in (2,9,12,1000)]
    starts += [(f"km{seed}",base.kmeans(seed)) for seed in (0,1,3,5,8,13,16,19)]
    bounds=[(None,None)]*(24*128)+[(-.5,1.5)]*24
    records=[]
    for name,C in starts:
        begin=time.time()
        p=np.r_[C.ravel(),np.full(24,base.tc)]
        result=minimize(evaluate,p,jac=True,method="L-BFGS-B",bounds=bounds,
                        options={"maxiter":1500,"ftol":1e-12,"gtol":1e-8,"maxcor":25,"maxls":40})
        val,C,D,t,parts=evaluate(result.x,details=True)
        np.savez(f"/work/tensor24_{name}.npz",C=C,D=D,t=t,value=val,parts=parts,parameters=result.x)
        print(name,"objective",val,"iterations",result.nit,"seconds",time.time()-begin,
              "thresholds",np.round(np.quantile(t,[0,.25,.5,.75,1]),4),
              "first-six parts",np.round(parts[:6],4),flush=True)
        records.append((val,name))
    records.sort()
    np.savez("/work/tensor24_model.npz",best_name=records[0][1],source_parts=source_parts,degree=24)
    print("ranked tensor objectives",records,flush=True)
'''
open("/work/refine_weight_tensors.py","w").write(code)
exec(compile(code,"/work/refine_weight_tensors.py","exec"),{"__name__":"__main__"})
