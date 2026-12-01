# WHY: Analytically construct an affine sensor inverse from posterior moments; no network is run or behavior fitted.
import sys
sys.path.insert(0,"/work")
import numpy as np
from sensor_model import transform
D=np.load("/work/source_data.npz")
T=np.load("/work/stats.npz")
R=np.load("/work/sensor_posterior.npz")
samples=R["samples"]
C,mu,P=T["C"],D["mu"],D["P"]
pairs=D["planes"].astype(int)
N=len(samples)
As=np.zeros((N,12,12))
Bs=np.zeros_like(As)
for b,(i,j) in enumerate(pairs):
    th=samples[:,b]; l=samples[:,6+b]
    c,s=np.cos(th),np.sin(th)
    g,ig=np.exp(l),np.exp(-l)
    As[:,i,i]=g*c; As[:,i,j]=-g*s
    As[:,j,i]=g*s; As[:,j,j]=g*c
    Bs[:,i,i]=ig*c; Bs[:,i,j]=ig*s
    Bs[:,j,i]=-ig*s; Bs[:,j,j]=ig*c
sensor_means=As@mu+samples[:,12:]
EA=As.mean(axis=0)
mbar=sensor_means.mean(axis=0)
EACA=np.einsum("sij,jk,slk->il",As,C,As,optimize=True)/N
centered=sensor_means-mbar
mean_uncertainty=centered.T@centered/N
V=EACA+mean_uncertainty
cross=C@EA.T
B=np.linalg.solve(V,cross.T).T
newP=P@B

# Compare only analytic original-reading reconstruction risk under the moment model.
def risk(B0,center):
    d=mbar-center
    V0=V+np.outer(d,d)
    E=C+B0@V0@B0.T-B0@EA@C-C@EA.T@B0.T
    return np.trace(P@E@P.T),np.linalg.eigvalsh(P@E@P.T)
Em=np.load("/work/covariance_estimate.npz")
Jm=np.load("/work/joint_map.npz")
Bavg=Bs.mean(axis=0)
Bbeta=np.einsum("sij,sj->si",Bs,samples[:,12:]).mean(axis=0)
center_inverse_average=np.linalg.solve(Bavg,mu+Bbeta)
checks=[
    ("covariance-only inverse",np.linalg.inv(Em["A"]),T["mean"]),
    ("bounded joint MAP inverse",np.linalg.inv(Jm["A"]),Jm["A"]@mu+Jm["params"][12:]),
    ("posterior mean inverse",Bavg,center_inverse_average),
    ("uncertainty-aware affine inverse",B,mbar)
]
np.set_printoptions(precision=7,suppress=True,linewidth=160)
for label,b,c in checks:
    r,e=risk(b,c)
    print(label,"model-based normalized reconstruction risk",r)
print("new mu",mbar)
print("new P singular values",np.linalg.svd(newP,compute_uv=False))
print("normalized reconstruction-error eigenvalues",risk(B,mbar)[1])
print("source-normalized RMS error per coordinate",np.sqrt(risk(B,mbar)[0]/12))
out={k:np.array(D[k],dtype=np.float64,copy=True) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
out["mu"]=np.asarray(mbar,dtype=np.float64)
out["P"]=np.asarray(newP,dtype=np.float64)
np.savez("/work/answer.npz",**out)
np.savez("/work/inverse_design.npz",EA=EA,EACA=EACA,mean_uncertainty=mean_uncertainty,
         predictive_covariance=V,B=B,new_mu=mbar,normalized_risk=risk(B,mbar)[0])
print("saved /work/answer.npz")
print("classifier layers unchanged",all(np.array_equal(out[k],D[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
