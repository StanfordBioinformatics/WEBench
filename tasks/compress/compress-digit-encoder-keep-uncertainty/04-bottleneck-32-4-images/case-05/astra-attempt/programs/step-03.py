# WHY: Prebuild rank-32 candidates by weighted matrix approximation only.
# No network outputs or per-input activations are computed or used.
import numpy as np, json
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
from pathlib import Path
s=np.load("/work/source_arrays.npz")
q=np.load("/work/input_metrics.npz")
W0,b,M,L=[s[k] for k in ("W","b","M","L")]
md,Cd,mc,Cc=[q[k] for k in ("decoder_mean","decoder_cov","cal_mean","cal_cov")]
Ed=Cd+np.outer(md,md)
Ec=Cc+np.outer(mc,mc)
D=np.diag(np.maximum(np.diag(Cd),1e-5))
ij=np.stack(np.unravel_index(np.arange(64),(8,8)),axis=1)
dist2=((ij[:,None,:]-ij[None,:,:])**2).sum(axis=2)
sd=np.sqrt(np.diag(D))
spatial=np.outer(sd,sd)*np.exp(-dist2/(2*.7**2))
I=np.eye(64)

# Fixed covariance/second-moment designs, specified before behavioral evaluation.
models=[
 ("uniform", I, np.zeros(64)),
 ("decoder", Ed+1e-5*I, md),
 ("dec_diag025", Ed+.25*D+1e-5*I, md),
 ("dec_diag100", Ed+D+1e-5*I, md),
 ("mix_diag025", .85*Ed+.15*Ec+.25*D+1e-5*I, .85*md+.15*mc),
 ("mix_diag100", .85*Ed+.15*Ec+D+1e-5*I, .85*md+.15*mc),
 ("mix_spatial", .85*Ed+.15*Ec+.5*spatial+1e-5*I, .85*md+.15*mc),
 ("pixel_diag", D+np.outer(md,md)+.15*Ec+1e-5*I, md),
]
nodes,weights=leggauss(64)
def gate_gram(m,cov):
    # Gaussian orthant probabilities from weight/summary-statistic products.
    v=W0@cov@W0.T
    z=(W0@m+b)/np.sqrt(np.maximum(np.diag(v),1e-20))
    rho=np.clip(v/np.sqrt(np.maximum(np.outer(np.diag(v),np.diag(v)),1e-40)),
                -1+1e-12,1-1e-12)
    p=ndtr(z)
    out=np.outer(p,p)
    angle=np.arcsin(rho)
    aa=z[:,None]; bb=z[None,:]
    acc=np.zeros_like(out)
    for node,weight in zip(nodes,weights):
        theta=(node+1)*angle/2
        r=np.sin(theta)
        acc+=weight*np.exp(-(aa*aa-2*r*aa*bb+bb*bb)/(2*np.cos(theta)**2))
    out+=angle*acc/(4*np.pi)
    np.fill_diagonal(out,p)
    return (out+out.T)/2,p

def roots(A):
    ev,Q=np.linalg.eigh((A+A.T)/2)
    ev=np.maximum(ev,max(ev.max()*1e-10,1e-12))
    return (Q*np.sqrt(ev))@Q.T,(Q/np.sqrt(ev))@Q.T

Path("/work/candidates").mkdir(exist_ok=True)
catalog=[]
A=M.T@M+L.T@L
A4=M.T@M+4*L.T@L
for cname,C,m in models:
    covariance=C-np.outer(m,m)
    P,p=gate_gram(m,covariance)
    base_diag=np.diag(np.diag(A))
    Hind=A*np.outer(p,p)+np.diag(np.diag(A)*p*(1-p))
    metrics=[
      ("hidden",np.eye(128)),
      ("diagonal",base_diag),
      ("half_gates",A+base_diag),
      ("ind_gates",Hind+.05*base_diag),
      ("joint_gates",A*P+.05*base_diag),
      ("joint_L4",A4*P+.05*np.diag(np.diag(A4))),
    ]
    T,Ti=roots(C)
    for hname,H in metrics:
        S,Si=roots(H)
        left,sv,right=np.linalg.svd(S@W0@T,full_matrices=False)
        U=(Si@left[:,:32])*np.sqrt(sv[:32])
        V=np.sqrt(sv[:32])[:,None]*(right[:32]@Ti)
        path=f"/work/candidates/{cname}__{hname}.npz"
        np.savez(path,U=U.astype(np.float64),V=V.astype(np.float64))
        catalog.append({"id":len(catalog),"path":path,"input_metric":cname,
                        "head_metric":hname,
                        "weighted_residual":float(np.sum(sv[32:]**2)/np.sum(sv**2)),
                        "weight_error":float(np.linalg.norm(U@V-W0))})
    print(cname,"gate probability quantiles",
          np.round(np.quantile(p,[0,.25,.5,.75,1]),3),
          "input tail fraction",np.linalg.eigvalsh(C)[:32].sum()/np.trace(C))
json.dump(catalog,open("/work/catalog.json","w"),indent=2)
print("Prebuilt",len(catalog),"candidates.")
for item in catalog:
    print(item["id"],Path(item["path"]).stem,
          "weighted residual",round(item["weighted_residual"],6),
          "weight error",round(item["weight_error"],4))
