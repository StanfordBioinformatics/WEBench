# WHY: Construct rank-32 factors by weight-only generalized SVD, before any behavioral evaluation.
import numpy as np, json
from pathlib import Path
s=np.load("/work/source_arrays.npz")
cs=np.load("/work/input_metrics.npz")
mean=np.load("/work/moments.npz")["mean"]
A=s["W"]
Q=s["M"].T@s["M"] + s["L"].T@s["L"]
Hd=np.diag(np.diag(Q))
Hm=Hd+Q
def root(C):
    ev,E=np.linalg.eigh((C+C.T)/2)
    assert ev.min()>0
    return (E*np.sqrt(ev))@E.T, (E/np.sqrt(ev))@E.T
def compress(C,H,exact_mean=False):
    Cr,Ci=root(C); Hr,Hi=root(H)
    T=Hr@A@Cr
    if not exact_mean:
        p,t,q=np.linalg.svd(T,full_matrices=False)
        U=Hi@(p[:,:32]*np.sqrt(t[:32]))
        V=(np.sqrt(t[:32])[:,None]*q[:32])@Ci
    else:
        anchor=T@(Ci@mean)
        anchor/=np.linalg.norm(anchor)
        row=anchor@T
        residual=T-np.outer(anchor,row)
        p,t,q=np.linalg.svd(residual,full_matrices=False)
        P=np.column_stack((anchor,p[:,:31]))
        F=np.vstack((row,t[:31,None]*q[:31]))
        U=Hi@P
        V=F@Ci
    return U,V
designs=[
    ("svd",np.eye(64),np.eye(128),False),
    ("diagonal",cs["diagonal"],Hd,False),
    ("empirical_diagonal",cs["empirical"],Hd,False),
    ("empirical_mixed",cs["empirical"],Hm,False),
    ("decoder_mixed",cs["decoder_kernel"],Hm,False),
    ("hybrid_diagonal",cs["hybrid"],Hd,False),
    ("hybrid_mixed",cs["hybrid"],Hm,False),
    ("hybrid_mean_exact",cs["hybrid"],Hm,True),
    ("gram_mixed",cs["decoder_gram"],Hm,False),
]
manifest={}
for name,C,H,exact in designs:
    U,V=compress(C,H,exact)
    file=f"/work/{name}.npz"
    np.savez(file,U=U.astype(np.float64),V=V.astype(np.float64))
    E=U@V-A
    proxy=float(np.trace(Hm@E@cs["hybrid"]@E.T))
    mean_error=float(np.linalg.norm(E@mean))
    manifest[name]=file
    print(name,"hybrid weighted squared error",round(proxy,6),
          "linear mean residual",round(mean_error,6),
          "max factor",max(abs(U).max(),abs(V).max()))
Path("/work/candidates.json").write_text(json.dumps(manifest,indent=2))
# Stress inputs are mild spatial perturbations, used only for EXECUTE comparisons.
X=s["X_cal"].reshape(16,8,8)
stress=np.empty_like(X)
for i,im in enumerate(X):
    shifted=np.zeros_like(im)
    mode=i%4
    if mode==0: shifted[:,1:]=im[:,:-1]
    elif mode==1: shifted[:,:-1]=im[:,1:]
    elif mode==2: shifted[1:,:]=im[:-1,:]
    else: shifted[:-1,:]=im[1:,:]
    stress[i]=np.round(16*(.75*im+.25*shifted))/16
np.save("/work/stress.npy",stress.reshape(16,64))
print("Saved nine fixed candidates and 16 mild spatial stress inputs.")
