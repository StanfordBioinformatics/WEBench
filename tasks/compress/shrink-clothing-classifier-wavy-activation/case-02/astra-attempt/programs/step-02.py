# WHY: Construct fixed rank-8 designs using only matrix spectra, weight-derived
# metrics, and Snake's exact affine-plus-bounded-residual decomposition.
import numpy as np, json
from scipy.linalg import eigh
from pathlib import Path
w=np.load("/work/source_weights.npz")
W1,W2,W3,b1,b2=(w[k] for k in ["W1","W2","W3","b1","b2"])
C=W3-W3.mean(axis=0,keepdims=True)  # softmax ignores common logit shifts
I=np.eye(128)
Q=C.T@C
D=np.diag(np.diag(Q))
R=W1@W1.T
m=b1+1.0

def rootpair(H):
    s,u=eigh((H+H.T)*.5)
    s=np.maximum(s,1e-12)
    return (u*np.sqrt(s))@u.T,(u/np.sqrt(s))@u.T

def design(name,H,G,center=True):
    S,Si=rootpair(H)
    T,_=rootpair(G)
    _,s,Vt=np.linalg.svd(T@W2@S,full_matrices=False)
    V=Vt[:8].T
    A=W2@S@V
    B=V.T@Si
    bias=b2+(W2-A@B)@m if center else b2.copy()
    p="/work/"+name+".npz"
    np.savez(p,A=A.astype(np.float64),B=B.astype(np.float64),b2p=bias.astype(np.float64))
    return {"name":name,"path":p,"weighted_residual_fraction":float(np.sum(s[8:]**2)/np.sum(s**2)),
            "W2_residual":float(np.linalg.norm(W2-A@B)),
            "centered_readout_residual":float(np.linalg.norm(C@(W2-A@B))),
            "bias_norm":float(np.linalg.norm(bias))}

# Spatial metrics encode locality of the known 28x28 weight layout, not examples.
# Each has unit diagonal and is a separable Gaussian positive-definite matrix.
coords=np.arange(28)
def spatial_metric(length):
    K=np.exp(-.5*((coords[:,None]-coords[None,:])/length)**2)
    return W1@np.kron(K,K)@W1.T + .5*I

designs=[
    ("svd_plain",I,I,False),
    ("svd_centered",I,I,True),
    ("upstream",R+.5*I,I,True),
    ("readout",I,Q,True),
    ("two_sided",R+.5*I,Q,True),
    ("sensitivity",R+.5*I,Q+.5*D,True),
    ("local_readout",spatial_metric(1.5),Q,True),
    ("local_sensitivity",spatial_metric(1.5),Q+.5*D,True),
    ("smooth_readout",spatial_metric(3.0),Q,True),
    ("smooth_sensitivity",spatial_metric(3.0),Q+.5*D,True),
]
records=[design(*args) for args in designs]
Path("/work/designs.json").write_text(json.dumps(records,indent=2))
for r in records:
    print(r)
