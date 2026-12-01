# WHY: Test a weight-space subspace model for nonuniform first-layer damage; the objective compares only weight matrices.
import numpy as np
from scipy.optimize import minimize_scalar
d=np.load("/work/source_head.npz"); A=d["A"]; a=d["a"]; B=d["B"]; b=d["b"]
sd=A.std(1); gate=np.clip((sd-.052)/.010,0,1)
src=np.array([0,4,7,5,6,11]); groups=[([0,4,7],1),([5,6,11],9)]
Bc=B-B.mean(0)
Br=B.copy()
for ss,t in groups:
    Br[ss]+=gate[None,:]*(.027+.06*Bc[ss])
    Br[t]-=gate*(.022+.01*Bc[ss].sum(0))
er=(Br[[0,4,7]].mean(0)-Br[1])+1.4*(Br[[5,6,11]].mean(0)-Br[9])
deriv=gate*(1-np.tanh(er/.15)**2)
H=(Br-Br.mean(0)).T
Ac=A-A.mean(1,keepdims=True)
M=np.asarray(W["mislabel_matrix"]); C=np.eye(12)-M
N=np.c_[np.ones(128),1-gate]
def evaluate(lam,C,H=H):
    P=deriv[:,None]*(H@C.T)
    Z=np.c_[H-lam*P,N]
    coef=np.linalg.lstsq(Z,Ac,rcond=1e-9)[0]
    resid=Ac-Z@coef
    return np.sum(resid**2),coef,P
for gscale in [False,True]:
    HH=H*(np.sqrt(gate[:,None]) if gscale else 1)
    sol=minimize_scalar(lambda l:evaluate(l,C,HH)[0],bounds=(-.65,.75),method="bounded")
    print("gate H",gscale,"best lambda",sol.x,"residual squared",sol.fun,"at zero",evaluate(0,C,HH)[0])
    for l in [-.3,0,.1,.2,.3,.5]:
        loss,coef,P=evaluate(l,C,HH)
        edit=l*P@coef[:12]
        print(l,"loss",loss,"candidate correction RMS",np.sqrt(np.mean(edit**2)))
# Relabelled weight-index controls, not examples or network evaluations.
rng=np.random.default_rng(19); controls=[]
for it in range(100):
    perm=rng.permutation(12); Cp=C[np.ix_(perm,perm)]
    sol=minimize_scalar(lambda l:evaluate(l,Cp)[0],bounds=(-.65,.75),method="bounded")
    controls.append([sol.x,evaluate(0,Cp)[0]-sol.fun])
print("true optimum",minimize_scalar(lambda l:evaluate(l,C)[0],bounds=(-.65,.75),method="bounded"))
print("control lambda / loss improvement quantiles:\n",np.quantile(controls,[.05,.25,.5,.75,.95],axis=0))
print("attention weight norm / range",np.linalg.norm(W["attn_q"]),np.min(W["attn_q"]),np.max(W["attn_q"]))
np.savez("/work/provisional_output.npz",B=Br,gate=gate,error=er)
