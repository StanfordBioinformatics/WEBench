# WHY: Compare heads modulo exact ReLU/argmax scaling symmetries, using weight-only objectives.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=180)
base=np.load("/work/base_heads.npz"); A,B=base["A"],base["B"]
F=np.load("/work/edit_families.npz"); H=[np.load(f"/work/head{j}.npz") for j in range(10)]
refs={
    "A_1.6":(A+1.6*F["FA1"],B+1.6*F["FA2"]),
    "B_1.6":(A+1.6*F["FB1"],B+1.6*F["FB2"]),
    "C_full":(A+F["FC1"],B+F["FC2"]),
    "C_rank1":(H[6]["A"],B+F["FC2"]),
}
def centered(b):
    return b-b.mean(axis=0,keepdims=True)
def align(aa,bb,ar,br):
    bb=centered(bb);br=centered(br)
    na=np.sum(ar*ar);nb=np.sum(br*br)
    # exp(t_i) rescales hidden neuron i; exp(t[-1]) rescales all logits.
    def obj(t):
        s=np.exp(t[:-1]);c=np.exp(t[-1])
        da=s[:,None]*aa-ar
        bc=c*bb.copy()
        bc[:,:-1]/=s[None,:]
        db=bc-br
        val=np.sum(da*da)/na+np.sum(db*db)/nb
        grad=np.empty_like(t)
        grad[:-1]=2*np.sum(da*(s[:,None]*aa),axis=1)/na-2*np.sum(db[:,:-1]*bc[:,:-1],axis=0)/nb
        grad[-1]=2*np.sum(db*bc)/nb
        return val,grad
    fit=minimize(obj,np.zeros(129),jac=True,method="L-BFGS-B",bounds=[(-2,2)]*129,
                 options={"maxiter":500,"ftol":1e-12})
    s=np.exp(fit.x[:-1]);c=np.exp(fit.x[-1])
    ba=c*bb.copy();ba[:,:-1]/=s[None,:]
    return (np.linalg.norm(s[:,None]*aa-ar)/np.sqrt(na),
            np.linalg.norm(ba-br)/np.sqrt(nb),c,np.quantile(s,[.1,.5,.9]),fit.success)
for name,(ar,br) in refs.items():
    print("\nREFERENCE",name)
    for j,h in enumerate(H):
        print(j,align(h["A"],h["B"],ar,br))
