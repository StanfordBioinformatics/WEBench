# WHY: Compare low-rank Gram-preserving kernel constructions using weight algebra only.
import numpy as np
z=np.load("/work/source_weights.npz")
m=np.load("/work/metric_analysis.npz")
p=np.load("/work/projection_analysis.npz")
prod=np.load("/work/product_analysis.npz")
wc,R,T,U=p["wc"],p["R"],p["T"],p["U"]
base=p["dcbase"]; proj=p["proj"]
raw=np.array([[-1.,1.],[0.,-2.],[1.,1.]])
Q=[]
for c in range(3):
    gram=raw.T@T[c]@raw
    val,vec=np.linalg.eigh(gram)
    Q.append(raw@vec@np.diag(1/np.sqrt(val))@vec.T)
Q=np.array(Q)
u0=np.einsum("ocp,cpq,cqk->ock",proj-base,T,Q).reshape(32,6)
G=np.einsum("ocp,cpq,rcq->or",wc,R,wc)
Gbase=np.einsum("ocp,cpq,rcq->or",base,T,base)
vals,vecs=np.linalg.eigh(G-Gbase)
order=np.argsort(vals)[::-1]
print("Residual Gram eigenvalues:",np.round(vals[order],4))
F=vecs[:,order[:6]]*np.sqrt(np.maximum(vals[order[:6]],0))
left,_,right=np.linalg.svd(F.T@u0)
ug=F@(left@right)
radius=np.sqrt(np.maximum(np.diag(G-Gbase),1e-12))
ugn=ug*(radius/np.linalg.norm(ug,axis=1))[:,None]
def to_coeff(u):
    return base+np.einsum("ock,cpk->ocp",u.reshape(32,3,2),Q)
def measures(a):
    va=np.einsum("ocp,cpq,ocq->o",a,T,a)
    ip=np.einsum("ocp,cpq,ocq->o",wc,U,a)
    Gt=np.einsum("ocp,cpq,rcq->or",a,T,a)
    ep=0.
    for c in range(3):
        t=a[:,c].ravel()
        ep+=t@prod["Hcomp"][c]@t-2*prod["gcomp"][c]@t+prod["ccomp"][c]
    return (np.sqrt(np.sum(np.diag(G)+va-2*ip)/np.trace(G)),
            np.sqrt(ep/prod["ccomp"].sum()),
            np.linalg.norm(Gt-G)/np.linalg.norm(G),
            np.sqrt(va/np.diag(G)))
for name,u in [("gram_projection",ug),("gram_normed",ugn)]:
    a=to_coeff(u)
    print(name,"kernel, product, Gram errors:",measures(a)[:3])
    print("norm ratios",np.round(measures(a)[3],3))
    wrgb=np.einsum("ac,oap->ocp",m["color_basis"],a).reshape(32,3,1,3)
    np.savez("/work/"+name+".npz",conv1_w=wrgb,conv1_b=z["conv1_b"])
np.savez("/work/gram_analysis.npz",Q=Q,u0=u0,ug=ug,ugn=ugn,radius=radius,G=G,Gbase=Gbase)
