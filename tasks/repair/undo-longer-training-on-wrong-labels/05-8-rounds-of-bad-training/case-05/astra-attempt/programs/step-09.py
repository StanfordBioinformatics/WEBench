# WHY: Check output-repair parameters against adjacent-layer weight Grams, not against network behavior.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/head_source.npz"); P=np.load("/work/output_provisional.npz")
T=np.load("/work/gram_trajectory.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
A0=T["A_proposed"]; R=P["R"]
missing=np.array([2,3,4,7,8,9]);recv=np.array([10,11])
off=np.triu_indices(128,1)
def gramvec(G,normalize):
    if normalize:
        G=G/np.sqrt(np.maximum(1e-15,np.outer(np.diag(G),np.diag(G))))
    v=G[off].copy();v-=v.mean();v/=np.linalg.norm(v)
    return v
def score(C0,Aref,normalize):
    Z=C0-C0.mean(0,keepdims=True)
    return float(gramvec(Z.T@Z,normalize)@gramvec(Aref@Aref.T,normalize))
def make(p):
    base,kappa,drift,rho=p
    shift=np.maximum(base,kappa*C[recv].max(0)-C[missing].max(0))
    Z=C.copy();Z[missing]+=shift
    for ii,r in [([4,7,8],10),([2,3,9],11)]:
        Z[r]=(C[r]-rho*Z[ii].mean(0)-drift)/(1-rho)
    return Z
p0=np.array([float(P["base"]),.5,float(P["receiver_shift"]),.25])
print("Default parameters",p0)
results={}
for center in [False,True]:
    Ref=A0-A0.mean(1,keepdims=True) if center else A0
    for normalize in [False,True]:
        key=f"center{center}_norm{normalize}"
        print(key,"source C score",score(C,Ref,normalize),"provisional C score",score(R,Ref,normalize))
        opt=minimize(lambda p:-score(make(p),Ref,normalize),p0,
                     bounds=[(0,.08),(0,1),(0,.08),(0,.5)],method="L-BFGS-B")
        print("  optimum",opt.x,"score",-opt.fun)
        results[key]=opt.x
np.savez("/work/output_alignment.npz",**results)
