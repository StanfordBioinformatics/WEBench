# WHY: Optimize a kernel-only tradeoff among tensor-product error, local error, and kernel Gram preservation.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz")
m=np.load("/work/metric_analysis.npz")
p=np.load("/work/projection_analysis.npz")
pr=np.load("/work/product_analysis.npz")
ga=np.load("/work/gram_analysis.npz")
Q,base,radius=ga["Q"],p["dcbase"],ga["radius"]
G=ga["G"]; T=p["T"]
Csum=float(pr["ccomp"].sum()+pr["clocal"].sum())
Gnorm=float(np.sum(G*G))
H=pr["Hcomp"]+pr["Hlocal"]
g=pr["gcomp"]+pr["glocal"]
const=pr["ccomp"]+pr["clocal"]
print("Quadratic reference energy:",Csum,"Gram squared norm:",Gnorm)
def coeff(v):
    unit=v/np.linalg.norm(v,axis=1,keepdims=True)
    u=unit*radius[:,None]
    a=base+np.einsum("ock,cpk->ocp",u.reshape(32,3,2),Q)
    return a,u,unit
def objective(vflat,lam):
    v=vflat.reshape(32,6)
    a,u,unit=coeff(v)
    grad_a=np.empty_like(a)
    loss=0.
    for c in range(3):
        ac=a[:,c].ravel()
        loss+=(ac@H[c]@ac-2*g[c]@ac+const[c])/Csum
        grad_a[:,c]=(2*(H[c]@ac-g[c])/Csum).reshape(32,3)
    Gt=np.einsum("ocp,cpq,rcq->or",a,T,a)
    D=Gt-G
    loss+=lam*np.sum(D*D)/Gnorm
    grad_a+=4*lam/Gnorm*np.einsum("or,rcp,cpq->ocq",D,a,T)
    grad_u=np.einsum("ocp,cpk->ock",grad_a,Q).reshape(32,6)
    grad_v=(grad_u-unit*np.sum(grad_u*unit,axis=1,keepdims=True))
    grad_v*=radius[:,None]/np.linalg.norm(v,axis=1,keepdims=True)
    return loss,grad_v.ravel()
starts=[ga["u0"]* (radius/np.linalg.norm(ga["u0"],axis=1))[:,None],ga["ugn"]]
print("Candidate kernel magnitude comparison:")
for name in ["dc_normed","full_normed","gram_normed"]:
    wt=np.load("/work/"+name+".npz")["conv1_w"]
    print(name,"total L2",np.linalg.norm(wt),"max abs",np.max(np.abs(wt)))
for lam in [0.,.25,1.]:
    best=None
    for s in starts:
        res=minimize(lambda v:objective(v,lam),s.ravel(),jac=True,method="L-BFGS-B",
                     options={"maxiter":1800,"ftol":1e-12,"gtol":1e-8,"maxls":40})
        if best is None or res.fun<best.fun: best=res
    a,u,unit=coeff(best.x.reshape(32,6))
    Gt=np.einsum("ocp,cpq,rcq->or",a,T,a)
    ep=el=0.
    for c in range(3):
        ac=a[:,c].ravel()
        ep+=ac@pr["Hcomp"][c]@ac-2*pr["gcomp"][c]@ac+pr["ccomp"][c]
        el+=ac@pr["Hlocal"][c]@ac-2*pr["glocal"][c]@ac+pr["clocal"][c]
    wrgb=np.einsum("ac,oap->ocp",m["color_basis"],a).reshape(32,3,1,3)
    name="balanced_"+str(lam).replace(".","p")
    np.savez("/work/"+name+".npz",conv1_w=wrgb,conv1_b=z["conv1_b"])
    print(name,"success",best.success,"iterations",best.nit,"objective",best.fun,
          "local/product/Gram relative errors",
          np.round([np.sqrt(el/pr["clocal"].sum()),np.sqrt(ep/pr["ccomp"].sum()),
                    np.linalg.norm(Gt-G)/np.sqrt(Gnorm)],4),
          "L2/max",np.linalg.norm(wrgb),np.max(np.abs(wrgb)))
