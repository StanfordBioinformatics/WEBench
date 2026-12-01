# WHY: Construct a fixed family of rank-32 weight approximations using only
# weight tensors and the calibration mean/covariance, before behavioral tests.
import numpy as np, json
A=np.asarray(W["W"])
M=np.asarray(W["M"]); L=np.asarray(W["L"])
s=np.load("/work/input_statistics.npz")
m=s["mean"]; C=s["cov"]
I=np.eye(128)
G=M.T@M+2*(L.T@L)
G8=M.T@M+8*(L.T@L)
def powers(B):
    v,Q=np.linalg.eigh((B+B.T)/2)
    assert v.min()>0
    return (Q*np.sqrt(v))@Q.T, (Q*(1/np.sqrt(v)))@Q.T
def build(name,shrink,H,mean_exact=False):
    S=np.outer(m,m)+(1-shrink)*C+shrink*np.diag(np.diag(C))+1e-4*np.eye(64)
    Sh,Si=powers(S)
    H=H/np.trace(H)*128+1e-6*I
    Hh,Hi=powers(H)
    B=Hh@A@Sh
    if not mean_exact:
        P,t,Qt=np.linalg.svd(B,full_matrices=False)
        F=P[:,:32]*np.sqrt(t[:32])
        J=np.sqrt(t[:32,None])*Qt[:32]
    else:
        y=Hh@A@m
        y=y/np.linalg.norm(y)
        row=y@B
        B0=B-np.outer(y,row)
        P,t,Qt=np.linalg.svd(B0,full_matrices=False)
        F=np.column_stack([y,P[:,:31]*np.sqrt(t[:31])])
        J=np.vstack([row,np.sqrt(t[:31,None])*Qt[:31]])
    U=Hi@F; V=J@Si
    E=U@V-A
    np.savez("/work/"+name+".npz",U=U.astype(np.float64),V=V.astype(np.float64))
    print(name, "weighted relative error",np.linalg.norm(Hh@E@Sh)/np.linalg.norm(B),
          "cal-second-moment preactivation squared bound",np.trace(E@s["second"]@E.T),
          "mean-map error",np.linalg.norm(E@m),
          "max factor",max(np.abs(U).max(),np.abs(V).max()))
    return {"name":name,"path":"/work/"+name+".npz",
            "shrinkage":shrink,"mean_exact":mean_exact}
specs=[
    ("cov15_identity",.15,I,False),
    ("cov15_diagonal",.15,np.diag(np.diag(G)),False),
    ("cov05_joint",.05,G+np.diag(np.diag(G)),False),
    ("cov15_joint",.15,G+np.diag(np.diag(G)),False),
    ("cov35_joint",.35,G+np.diag(np.diag(G)),False),
    ("cov15_joint80",.15,4*G+np.diag(np.diag(G)),False),
    ("cov15_meanexact",.15,G+np.diag(np.diag(G)),True),
    ("cov15_logvar",.15,G8+np.diag(np.diag(G8)),False),
]
manifest=[build(*p) for p in specs]
with open("/work/candidates.json","w") as f: json.dump(manifest,f,indent=2)
X=np.load("/work/calibration.npy")
for j in range(4):
    np.save(f"/work/cal_{j}.npy",X[16*j:16*(j+1)])
print("Saved eight fixed candidates and four 16-image input batches.")
