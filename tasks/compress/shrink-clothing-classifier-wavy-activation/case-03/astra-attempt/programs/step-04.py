# WHY: Construct fixed rank-8 candidates using only weight products, weighted SVDs,
# and a bounded row-residual weight-space objective. No network is run or fitted.
import numpy as np, json
from scipy.fft import dctn
w=np.load("/work/source_weights.npz")
W1,W2,W3=w["W1"],w["W2"],w["W3"]
b1,b2=w["b1"],w["b2"]
V=(np.eye(10)-np.ones((10,10))/10)@W3
G=W1@W1.T
R=G+0.5*np.eye(128)
D=np.sum(V*V,axis=0)
Qpath=V.T@V
Qphase=Qpath+0.5*np.diag(D)

# Spatially weighted filter norm: a fixed two-pixel heat smoothing,
# normalized over the orthonormal spatial basis. These are transformed weights,
# not images or synthetic examples.
lam=4*np.sin(np.pi*np.arange(28)/(2*28))**2
heat=np.exp(-2*(lam[:,None]+lam[None,:]))
heat*=784/heat.sum()
Fd=dctn(W1.reshape(128,28,28),axes=(1,2),norm="ortho")
Fs=(Fd*np.sqrt(heat)[None,:,:]).reshape(128,784)
Gs=Fs@Fs.T
Rs=Gs+0.5*np.eye(128)

# Spectral signal emphasis, with scale fixed by the original filter energy.
g,U=np.linalg.eigh(G)
signal=np.maximum(g-g[0],0)**2
signal*=g.sum()/signal.sum()
Rg=(U*signal)@U.T+0.5*np.eye(128)

def root(R):
    s,u=np.linalg.eigh(R)
    return (u*np.sqrt(s))@u.T,(u*(1/np.sqrt(s)))@u.T
def compress(R,Q):
    L,Li=root(R)
    H=L@W2.T@Q@W2@L
    _,F=np.linalg.eigh((H+H.T)/2)
    F=F[:,-8:]
    A=W2@L@F
    B=F.T@Li
    return A,B
def robust_obj(A,B,R,V):
    E=W2-A@B
    t=np.sum((E@R)*E,axis=1)
    return np.sum((V@E@R)*(V@E))+np.dot(np.sum(V*V,axis=0),-np.expm1(-0.5*t))
def robust(R,V):
    d=np.sum(V*V,axis=0)
    A,B=compress(R,V.T@V+0.5*np.diag(d))
    old=robust_obj(A,B,R,V)
    initial=old
    for it in range(400):
        E=W2-A@B
        t=np.sum((E@R)*E,axis=1)
        Q=V.T@V+np.diag(0.5*d*np.exp(-0.5*t))
        A1,B1=compress(R,Q)
        val=robust_obj(A1,B1,R,V)
        if val>old+1e-8:
            raise RuntimeError("Non-monotone weight objective")
        A,B=A1,B1
        if abs(old-val)<1e-10*max(1,old):
            break
        old=val
    print("robust weight objective:",initial,"->",val,"iterations",it+1)
    return A,B

# Equalize each output row's composite-filter energy (weights only).
e=np.sum((V@W2@Fs)**2,axis=1)
scale=np.sqrt(np.mean(e)/e)
Vbal=scale[:,None]*V
Qbal=Vbal.T@Vbal+0.5*np.diag(np.sum(Vbal*Vbal,axis=0))

spec=[
    ("linear_path",R,Qpath),
    ("phase",R,Qphase),
    ("spatial_phase",Rs,Qphase),
    ("spatial_path",Rs,Qpath),
    ("spectral_phase",Rg,Qphase),
    ("spatial_robust",Rs,None),
    ("balanced_phase",Rs,Qbal),
    ("hidden_phase",np.eye(128),Qphase),
]
manifest=[]
for name,Ri,Qi in spec:
    A,B=robust(Ri,V) if Qi is None else compress(Ri,Qi)
    M=A@B
    # Balance the two factors by a final SVD of the weight matrix.
    u,s,vt=np.linalg.svd(M,full_matrices=False)
    A=u[:,:8]*np.sqrt(s[:8])
    B=np.sqrt(s[:8])[:,None]*vt[:8]
    b2p=b2+(W2-A@B)@(b1+np.ones(128))
    path="/work/"+name+".npz"
    np.savez(path,A=A.astype(np.float64),B=B.astype(np.float64),b2p=b2p.astype(np.float64))
    E=W2-A@B
    stats={
       "name":name,"path":path,
       "linear_relative":float(np.linalg.norm(V@E@W1)/np.linalg.norm(V@W2@W1)),
       "spatial_relative":float(np.linalg.norm(V@E@Fs)/np.linalg.norm(V@W2@Fs)),
       "weight_relative":float(np.linalg.norm(E)/np.linalg.norm(W2)),
       "bias_norm":float(np.linalg.norm(b2p)),
       "row_objective":float(robust_obj(A,B,Rs,V))
    }
    manifest.append(stats)
    print(stats)
print("Spatial Gram trace / ordinary:",np.trace(Gs)/np.trace(G))
print("Class balance scales:",scale)
with open("/work/candidates.json","w") as f: json.dump(manifest,f,indent=2)
