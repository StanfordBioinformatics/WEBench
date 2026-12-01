# WHY: Implement and optimize a low-rank decomposition of weight-product tensors only; no inputs, activations, or network outputs are used.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code = r'''
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import minimize
import time
W=np.load("/work/source_weights.npz")
Z=np.load("/work/folded.npz")
Q=np.load("/work/weight_geometry.npz")
F,b,A,a=[Z[k] for k in ("F","b","A","a")]
H=Q["H"]
G=.5*Q["Graw"]+.5*Q["Gcomposed"]
eig,E=np.linalg.eigh(G)
X=E*np.sqrt(np.maximum(eig,1e-12))[None,:]
sigma=W["bn6_gamma"].astype(float)*np.sqrt(W["bn6_var"]/(W["bn6_var"]+1e-5))
beta=W["bn6_beta"].astype(float)
threshold=beta/sigma
V=A*sigma[None,:]
salience=np.diag(V.T@H@V)
tc=np.average(threshold,weights=salience)
degrees=np.arange(1,7)
def coeff(t):
    t=np.asarray(t)
    phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    return np.array([ndtr(t) if n==1 else phi*eval_hermitenorm(n-2,-t)/np.sqrt(factorial(n)) for n in degrees])
qs=coeff(threshold)
qc=coeff(tc)
VG=V.T@H@V
source_parts=np.array([np.sum(VG*np.outer(q,q)*(G**n)) for n,q in zip(degrees,qs)])
source_norm=source_parts.sum()
ridge=1e-5
def evaluate(P, gradient=True, details=False):
    P=P.reshape(24,128)
    lens=np.linalg.norm(P,axis=1,keepdims=True)
    C=P/lens
    R=X@C.T
    S=C@C.T
    Ksc=np.zeros((128,24)); Kcc=np.zeros((24,24))
    dsc=np.zeros_like(Ksc); dcc=np.zeros_like(Kcc)
    for n,q,r in zip(degrees,qs,qc):
        Ksc+=q[:,None]*r*R**n
        Kcc+=r*r*S**n
        dsc+=n*q[:,None]*r*R**(n-1)
        dcc+=n*r*r*S**(n-1)
    cf=cho_factor(Kcc+ridge*np.eye(24),lower=True,check_finite=False)
    D=cho_solve(cf,(V@Ksc).T,check_finite=False).T
    DV=D.T@H@V
    DD=D.T@H@D
    loss=source_norm-2*np.sum(DV.T*Ksc)+np.sum(DD*Kcc)+ridge*np.trace(DD)
    if details:
        parts=np.array([sp-2*np.sum(DV.T*(q[:,None]*r*R**n))+np.sum(DD*(r*r*S**n))
                        for n,q,r,sp in zip(degrees,qs,qc,source_parts)])
        return loss/source_norm,C,D,parts,np.linalg.cond(Kcc+ridge*np.eye(24))
    grad=-2*(DV.T*dsc).T@X + 2*(DD*dcc)@C
    grad=(grad-np.sum(grad*C,axis=1,keepdims=True)*C)/lens
    return loss/source_norm,(grad/source_norm).ravel()
def kmeans(seed):
    rng=np.random.default_rng(seed)
    centres=[int(rng.choice(128,p=salience/salience.sum()))]
    mind=2-2*(X@X[centres[0]])
    for j in range(1,24):
        prob=np.maximum(mind,0)*salience
        centres.append(int(rng.choice(128,p=prob/prob.sum())))
        mind=np.minimum(mind,2-2*(X@X[centres[-1]]))
    C=X[centres].copy()
    for it in range(150):
        label=np.argmax(X@C.T,axis=1)
        N=np.array([(salience[label==j,None]*X[label==j]).sum(0) if np.any(label==j) else C[j] for j in range(24)])
        N/=np.linalg.norm(N,axis=1,keepdims=True)
        if np.max(np.abs(C-N))<1e-10: break
        C=N
    return C
if __name__=="__main__":
    print("threshold",tc,"tensor energies",source_parts,"ridge",ridge,flush=True)
    starts=[]
    for seed in range(20):
        C=kmeans(seed)
        val=evaluate(C.ravel())[0]
        starts.append((val,seed,C))
    starts.sort(key=lambda p:p[0])
    print("cluster start objectives",[(s,v) for v,s,c in starts],flush=True)
    # Check derivatives of the tensor objective with respect to weight directions.
    C=starts[0][2]
    v,g=evaluate(C.ravel())
    rng=np.random.default_rng(171)
    delta=rng.normal(size=C.size); delta/=np.linalg.norm(delta)
    eps=1e-5
    fd=(evaluate(C.ravel()+eps*delta)[0]-evaluate(C.ravel()-eps*delta)[0])/(2*eps)
    print("gradient check",float(g@delta),fd,flush=True)
    selected=starts[:3]
    _,_,Rt=np.linalg.svd((V*qs[0][None,:])@X,full_matrices=False)
    paired=np.concatenate((Rt[:12],-Rt[:12]))
    selected.append((evaluate(paired.ravel())[0],1000,paired))
    results=[]
    for _,seed,C in selected:
        begin=time.time()
        res=minimize(evaluate,C.ravel(),method="L-BFGS-B",jac=True,
                     options={"maxiter":1800,"ftol":1e-12,"gtol":1e-8,"maxcor":25,"maxls":40})
        val,C,D,parts,condition=evaluate(res.x,details=True)
        print("result",seed,"loss",val,"iterations",res.nit,"seconds",time.time()-begin,
              "parts",parts,"condition",condition,"status",res.message,flush=True)
        np.savez(f"/work/tensor_solution_{seed}.npz",C=C,D=D,value=val,parts=parts,parameters=res.x)
        results.append((val,seed))
    results.sort()
    best=results[0][1]
    np.savez("/work/tensor_model.npz",X=X,G=G,H=H,sigma=sigma,beta=beta,tc=tc,qs=qs,qc=qc,
             source_parts=source_parts,best_seed=best,ridge=ridge)
    print("ranked final objectives",results,flush=True)
'''
open("/work/factorize_weights.py","w").write(code)
exec(compile(code,"/work/factorize_weights.py","exec"),{"__name__":"__main__"})
