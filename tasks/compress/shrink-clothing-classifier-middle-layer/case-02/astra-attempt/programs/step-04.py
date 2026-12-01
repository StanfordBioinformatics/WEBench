# WHY: Construct a fixed candidate batch by weighted approximation of W2 tensors only.
# No images, sampled activations, network outputs, or EXECUTE results are used.
import numpy as np, json
from scipy.ndimage import gaussian_filter, gaussian_filter1d

z=np.load("/work/source_weights.npz")
W1,W2,W3=(z[k].astype(np.float64) for k in ("W1","W2","W3"))
b1,b2=(z[k].astype(np.float64) for k in ("b1","b2"))
C3=W3-W3.mean(axis=0,keepdims=True)
H=C3.T@C3

def roots(M):
    d,V=np.linalg.eigh((M+M.T)/2)
    d=np.maximum(d, max(d.max()*1e-10, 1e-12))
    return (V*np.sqrt(d))@V.T, (V/np.sqrt(d))@V.T

def filter_gram(sigma):
    if sigma==0:
        F=W1.copy()
    else:
        T=gaussian_filter1d(np.eye(28),sigma,axis=0,mode="reflect")
        scale=28/np.sum(T*T)
        F=scale*gaussian_filter(W1.reshape(128,28,28),
                    sigma=(0,sigma,sigma),mode="reflect").reshape(128,784)
    return F@F.T

grams={s:filter_gram(s) for s in (0,1.4,2.8,4.0)}
grams["multi"]=.25*grams[1.4]+.5*grams[2.8]+.25*grams[4.0]

def geometry(G):
    n=np.sqrt(np.maximum(np.diag(G),1e-12))
    K=.25*G+(G*G)/(4*np.pi*np.outer(n,n))
    K+=(.25-3/(4*np.pi))*np.diag(np.diag(G))
    # An algebraic reference direction derived only from source weight norms.
    c=n/np.sqrt(2*np.pi)+.5*b1
    return K,c

specs=[
    ("raw_gate",0,"gate",False),
    ("local_gate",1.4,"gate",False),
    ("broad_gate",2.8,"gate",False),
    ("coarse_gate",4.0,"gate",False),
    ("multi_diag","multi","diag",False),
    ("multi_gate","multi","gate",False),
    ("multi_balanced","multi","balanced",False),
    ("multi_norm","multi","gate",True),
]
manifest=[]
for name,gkey,qkind,restore in specs:
    K,c=geometry(grams[gkey])
    T=W2@K@W2.T
    n2=np.sqrt(np.maximum(np.diag(T),1e-12))
    rho=np.clip(T/np.outer(n2,n2),-1,1)
    base=H
    if qkind=="balanced":
        D=C3@T@C3.T
        d,V=np.linalg.eigh((D+D.T)/2)
        floor=.05*np.trace(D)/9
        L=(V/np.sqrt(np.maximum(d,floor)))@V.T
        base=C3.T@L@C3
        base*=np.trace(H)/np.trace(base)
    if qkind=="diag":
        Q=base+np.diag(np.diag(base))
    else:
        Q=base*(1+(2/np.pi)*np.arcsin(rho))
    Q+=np.eye(128)*np.trace(Q)*1e-10/128
    Kr,Ki=roots(K)
    Qr,Qi=roots(Q)
    U,s,Vt=np.linalg.svd(Qr@W2@Kr,full_matrices=False)
    A=(Qi@U[:,:6])*np.sqrt(s[:6])
    B=np.sqrt(s[:6,None])*(Vt[:6]@Ki)
    M=A@B
    if restore:
        p=np.maximum(np.einsum("ij,ij->i",M@K,M),1e-12)
        scale=np.clip((np.diag(T)/p)**.25,.5,2)
        A*=scale[:,None]
        M=A@B
    b2p=b2+(W2-M)@c
    path=f"/work/{name}.npz"
    np.savez(path,A=np.asarray(A,dtype=np.float64),
                  B=np.asarray(B,dtype=np.float64),
                  b2p=np.asarray(b2p,dtype=np.float64))
    rec={"name":name,"file":path,"geometry":gkey,"output_metric":qkind,
         "half_norm_restore":restore}
    manifest.append(rec)
    print(name, "weighted top6 fraction", round(np.sum(s[:6]**2)/np.sum(s**2),5),
          "bias norm",round(np.linalg.norm(b2p),3),
          "matrix norm",round(np.linalg.norm(M),3),
          "affine preservation residual",np.linalg.norm(M@c+b2p-(W2@c+b2)))
with open("/work/candidates.json","w") as f:
    json.dump(manifest,f,indent=2)
# Deterministic, predeclared comparison set and disjoint confirmation set.
comparison=[int(2.5*i) for i in range(80)]
confirmation=[i for i in range(200) if i not in comparison][:40]
with open("/work/evaluation_plan.json","w") as f:
    json.dump({"comparison":comparison,"confirmation":confirmation,
               "candidates":[r["file"] for r in manifest]},f,indent=2)
print("comparison",comparison)
print("confirmation",confirmation)
