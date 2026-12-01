# WHY: Build rank-6 candidates using only weight-tensor reconstruction objectives.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
import json
w=np.load("/work/source_weights.npz")
F,M,O,b=w["W1"],w["W2"],w["W3"],w["b2"]
Oc=O-O.mean(axis=0,keepdims=True)
H=Oc.T@Oc
xy=np.stack(np.meshgrid(np.arange(28),np.arange(28),indexing="ij"),axis=-1).reshape(-1,2)
d2=((xy[:,None,:]-xy[None,:,:])**2).sum(axis=2)
def psdroot(C,inverse=False):
    v,U=np.linalg.eigh((C+C.T)/2)
    v=np.maximum(v, max(v.max()*1e-10,1e-12))
    return (U*(1/np.sqrt(v) if inverse else np.sqrt(v)))@U.T
def angular(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-14))
    R=np.clip(G/np.outer(d,d),-1,1)
    C=np.outer(d,d)*(np.sqrt(np.maximum(1-R*R,0))+(np.pi-np.arccos(R))*R-1)/(2*np.pi)
    mu=d/np.sqrt(2*np.pi)+w["b1"]/2
    return (C+C.T)/2,mu
def gate_geometry(C,mu):
    S=M@C@M.T
    sd=np.sqrt(np.maximum(np.diag(S),1e-14))
    R=np.clip(S/np.outer(sd,sd),-.999999,.999999)
    t=(M@mu+b)/sd
    p=ndtr(t)
    P=np.outer(p,p)
    nodes,weights=leggauss(48)
    ti,tj=t[:,None],t[None,:]
    for x,q in zip(nodes,weights):
        r=R*(x+1)/2
        P += q*R/2*np.exp(-(ti*ti-2*r*ti*tj+tj*tj)/(2*(1-r*r)))/(2*np.pi*np.sqrt(1-r*r))
    np.fill_diagonal(P,p)
    # Remove numerical quadrature roundoff from the positive-semidefinite kernel.
    v,U=np.linalg.eigh((P+P.T)/2)
    return (U*np.maximum(v,0))@U.T
def lowrank(C,L,mu,renorm=False,center=True):
    Cr=psdroot(C); Ci=psdroot(C,True); Lr=psdroot(L)
    U,s,Vt=np.linalg.svd(Lr@M@Cr,full_matrices=False)
    V=Vt[:6].T
    Mp=(M@Cr@V)@(V.T@Ci)
    if renorm:
        old=np.einsum("ij,jk,ik->i",M,C,M)
        new=np.einsum("ij,jk,ik->i",Mp,C,Mp)
        r=np.minimum(2.,np.sqrt(old/np.maximum(new,1e-14)))
        Mp=r[:,None]*Mp
    bp=b+(M-Mp)@mu if center else b.copy()
    U2,s2,V2=np.linalg.svd(Mp,full_matrices=False)
    A=U2[:,:6]*np.sqrt(s2[:6])
    B=np.sqrt(s2[:6])[:,None]*V2[:6]
    return A,B,bp, np.sum(s[:6]**2)/np.sum(s**2)
G0=F@F.T
Gs={0:G0}
for length in [1,2,4,6]:
    Gs[length]=F@np.exp(-d2/(2*length**2))@F.T
# A weight-derived input-direction prior.
Gdirection=(G0@G0)*(784/np.trace(G0))
# A spatial envelope based on learned filter energy above an initialization-scale floor.
energy=np.mean(F*F,axis=0)
floor=np.quantile(energy,.1)
envelope=np.maximum(energy-floor,.05*np.mean(energy))
envelope=envelope/envelope.mean()
Fe=F*np.sqrt(envelope)[None,:]
Genvelope=Fe@np.exp(-d2/(2*4**2))@Fe.T
C4,mu4=angular(Gs[4])
P4=gate_geometry(C4,mu4)
D=np.diag(np.diag(H))
specs=[
 ("00_raw_svd",np.eye(128),np.eye(128),np.zeros(128),False,False),
 ("01_linear_paths",G0,H+D,np.zeros(128),False,False),
]
C0,mu0=angular(G0)
specs.append(("02_angular_constant",C0,H+D,mu0,False,True))
for name,G in [
    ("03_angular_local",G0),
    ("04_short_spatial",Gs[1]),
    ("05_medium_spatial",Gs[2]),
    ("06_broad_spatial",Gs[4]),
    ("07_global_spatial",Gs[6]),
    ("08_weight_directions",Gdirection),
    ("09_spatial_envelope",Genvelope),
]:
    C,mu=angular(G)
    P=gate_geometry(C,mu)
    L=H*P+.02*D
    specs.append((name,C,L,mu,False,True))
specs.append(("10_broad_constant",C4,H+D,mu4,False,True))
specs.append(("11_broad_norm_preserved",C4,H*P4+.02*D,mu4,True,True))
pathcov=Oc@M@C4@M.T@Oc.T
v,U=np.linalg.eigh((pathcov+pathcov.T)/2)
threshold=v.max()*1e-8
iv=np.zeros_like(v)
iv[v>threshold]=1/np.sqrt(v[v>threshold])
Hbal=Oc.T@((U*iv)@U.T)@Oc
specs.append(("12_broad_balanced",C4,Hbal*P4+.02*np.diag(np.diag(Hbal)),mu4,False,True))
specs.append(("13_broad_original_bias",C4,H*P4+.02*D,mu4,False,False))
manifest=[]
for name,C,L,mu,renorm,center in specs:
    A,B,bp,fraction=lowrank(C,L,mu,renorm,center)
    path="/work/"+name+".npz"
    np.savez(path,A=A.astype(np.float64),B=B.astype(np.float64),b2p=bp.astype(np.float64))
    residual=M-A@B
    entry=dict(name=name,path=path,weighted_retention=float(fraction),
               weight_error=float(np.linalg.norm(residual)/np.linalg.norm(M)),
               bias_change=float(np.linalg.norm(bp-b)))
    manifest.append(entry)
    print(name, "retention",round(fraction,4),"weight error",round(entry["weight_error"],4),
          "bias change",round(entry["bias_change"],4))
with open("/work/candidates.json","w") as f: json.dump(manifest,f,indent=2)
# Save the complete pre-evaluation design and metric tensors for auditability.
np.savez("/work/weight_metrics.npz",G0=G0,G1=Gs[1],G2=Gs[2],G4=Gs[4],G6=Gs[6],
         Gdirection=Gdirection,Genvelope=Genvelope,C4=C4,mu4=mu4,P4=P4,H=H,Hbal=Hbal)
print("Built",len(manifest),"candidates; no network evaluations used.")
