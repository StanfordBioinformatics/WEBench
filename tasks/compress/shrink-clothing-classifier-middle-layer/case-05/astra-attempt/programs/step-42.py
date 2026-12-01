# WHY: Solve three weight-only path reconstruction objectives; no behavioral data are read.
import numpy as np, json
w=np.load("/work/source_weights.npz")
F,M,O=w["W1"],w["W2"],w["W3"]
Oc=O-O.mean(axis=0,keepdims=True)
Dout=np.diag(np.sum(Oc*Oc,axis=0))
Gin=F@F.T
Din=np.diag(np.diag(Gin))
def root(C,inverse=False):
    s,U=np.linalg.eigh((C+C.T)/2)
    s=np.maximum(s,s.max()*1e-12)
    return (U*(1/np.sqrt(s) if inverse else np.sqrt(s)))@U.T
# Diagonal metrics are squared norms of explicit paths through adjacent weight tensors.
# The third objective retains cross-path inner products on the upstream side.
designs=[
    ("14_downstream_paths",np.eye(128),Dout),
    ("15_joint_path_norms",Din,Dout),
    ("16_correlated_upstream_paths",Gin,Dout)
]
manifest=[]
for name,C,L in designs:
    Cr,Ci,Lr=root(C),root(C,True),root(L)
    _,s,Vt=np.linalg.svd(Lr@M@Cr,full_matrices=False)
    V=Vt[:6].T
    Mp=(M@Cr@V)@(V.T@Ci)
    U2,s2,V2=np.linalg.svd(Mp,full_matrices=False)
    A=U2[:,:6]*np.sqrt(s2[:6])
    B=np.sqrt(s2[:6])[:,None]*V2[:6]
    path="/work/"+name+".npz"
    np.savez(path,A=np.asarray(A,dtype=np.float64),B=np.asarray(B,dtype=np.float64),
             b2p=np.asarray(w["b2"],dtype=np.float64))
    row=dict(name=name,path=path,weighted_retention=float(np.sum(s[:6]**2)/np.sum(s**2)),
             weight_error=float(np.linalg.norm(M-Mp)/np.linalg.norm(M)))
    manifest.append(row)
    print(row)
with open("/work/path_candidates.json","w") as f: json.dump(manifest,f,indent=2)
