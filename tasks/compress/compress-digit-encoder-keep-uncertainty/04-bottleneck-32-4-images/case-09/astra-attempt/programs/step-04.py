# WHY: Build a fixed set of rank-32 candidates by weighted matrix approximation only.
import numpy as np, json
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
A=np.load("/work/source_arrays.npz")
T=np.load("/work/metrics.npz")
W0=A["W"]; P=T["P"]; m=T["m"]
n=128; rank=32

def roots(B):
    v,Q=np.linalg.eigh((B+B.T)/2)
    v=np.maximum(v, max(v.max()*1e-10,1e-12))
    return (Q*np.sqrt(v))@Q.T,(Q*(1/np.sqrt(v)))@Q.T

def orthant_metric(S):
    cov=W0@S@W0.T
    sd=np.sqrt(np.maximum(np.diag(cov),1e-16))
    t=(W0@m+A["b"])/sd
    p=ndtr(t)
    rho=np.clip(cov/np.outer(sd,sd),-1,1)
    theta=np.arcsin(rho)
    pair=np.outer(p,p)
    nodes,weights=leggauss(64)
    ti=t[:,None]; tj=t[None,:]
    for node,weight in zip(nodes,weights):
        ang=theta*(node+1)/2
        sn=np.sin(ang); cs2=np.maximum(np.cos(ang)**2,1e-16)
        exponent=-(ti*ti-2*ti*tj*sn+tj*tj)/(2*cs2)
        pair+=weight*theta*np.exp(np.minimum(exponent,0))/(4*np.pi)
    np.fill_diagonal(pair,p)
    pair=(pair+pair.T)/2
    Q=P*pair
    # Small unstructured floor prevents neglected low-probability rows from drifting.
    floor=0.001*np.mean(np.diag(P))*np.eye(n)
    diagonal=np.diag((0.10+0.90*p)*np.diag(P))+floor
    gate=0.90*Q+0.10*np.diag(np.diag(P))+floor
    conservative=0.50*Q+0.50*np.diag(np.diag(P))+floor
    return diagonal,gate,conservative

def build(name,C,B):
    Cr,Ci=roots(C); Br,Bi=roots(B)
    u,s,vt=np.linalg.svd(Br@W0@Cr,full_matrices=False)
    U=(Bi@u[:,:rank])*np.sqrt(s[:rank])
    V=(np.sqrt(s[:rank])[:,None]*vt[:rank])@Ci
    np.savez("/work/"+name+".npz",U=U.astype(np.float64),V=V.astype(np.float64))
    err=U@V-W0
    print(name, "metric residual",np.linalg.norm(Br@err@Cr),
          "matrix residual",np.linalg.norm(err),
          "largest entry",max(np.max(np.abs(U)),np.max(np.abs(V))))
    return {"name":name,"path":"/work/"+name+".npz"}

manifest=[]
manifest.append(build("plain",np.eye(64),np.eye(128)))
for label,key in [("diagonal","Sdiagonal"),("decoder","Sdecoder"),("spatial","Sspatial")]:
    S=T[key]; C=S+np.outer(m,m)
    Bdiag,Bgate,Brobust=orthant_metric(S)
    manifest.append(build("head_"+label,C,Bdiag))
    manifest.append(build("gate_"+label,C,Bgate))
    if label=="decoder":
        manifest.append(build("conservative_decoder",C,Brobust))
with open("/work/candidates.json","w") as f:
    json.dump(manifest,f,indent=2)

# Fixed translation stress set, generated only for later EXECUTE comparisons.
X=A["X_cal"].reshape(4,8,8)
aug=[]
for dr,dc in [(0,-1),(0,1),(-1,0),(1,0)]:
    for image in X:
        shifted=np.zeros_like(image)
        rs=slice(max(0,-dr),min(8,8-dr))
        cs=slice(max(0,-dc),min(8,8-dc))
        rt=slice(max(0,dr),min(8,8+dr))
        ct=slice(max(0,dc),min(8,8+dc))
        shifted[rt,ct]=image[rs,cs]
        aug.append(shifted.ravel())
np.save("/work/translations.npy",np.array(aug))
for j in range(4):
    np.save(f"/work/translations_{j}.npy",np.array(aug[j*4:(j+1)*4]))
print("Candidates:", [x["name"] for x in manifest])
