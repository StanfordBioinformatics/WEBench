# WHY: Construct rank-24 candidates from weight-only quadratic objectives and supplied data summaries.
import numpy as np, json
s = np.load("/work/source_arrays.npz")
t = np.load("/work/summaries.npz")
W0, M, L = s["W"], s["M"], s["L"]
m, C, S = t["mean"], t["cov"], t["second"]
I64, I128 = np.eye(64), np.eye(128)
G = M.T @ M + L.T @ L
diagG = np.diag(np.diag(G))
metrics = {
    "plain": I128,
    "diag": diagG,
    "balanced": G + diagG,
    "strong": G + 0.25*diagG,
}
def root(A, inverse=False):
    v, Q = np.linalg.eigh((A+A.T)/2)
    v = np.maximum(v, max(v.max()*1e-12, 1e-14))
    f = 1/np.sqrt(v) if inverse else np.sqrt(v)
    return (Q*f) @ Q.T
def compress(name, R, T):
    Rh, Ri = root(R), root(R,True)
    Th, Ti = root(T), root(T,True)
    P, sv, Q = np.linalg.svd(Rh @ W0 @ Th, full_matrices=False)
    z = np.sqrt(sv[:24])
    U = (Ri @ P[:,:24])*z
    V = z[:,None]*(Q[:24] @ Ti)
    path = "/work/"+name+".npz"
    np.savez(path, U=U.astype(np.float64), V=V.astype(np.float64))
    weighted_tail = float(np.sum(sv[24:]**2)/np.sum(sv**2))
    print(name, "weighted residual fraction", round(weighted_tail,6),
          "factor max", round(max(abs(U).max(),abs(V).max()),3))
    return path
paths=[]
paths.append(compress("svd", I128, I64))
for shrink in [0.05,0.2,0.5]:
    T = np.outer(m,m)+(1-shrink)*C+shrink*np.diag(np.diag(C))+0.0005*I64
    for key,R in metrics.items():
        paths.append(compress(f"cov{int(shrink*100):02d}_{key}",R,T))
# A fixed quarter-pixel translation prior, applied only to second-moment matrices.
Ts=[]
for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
    A=np.zeros((64,64))
    for r in range(8):
        for c in range(8):
            rr,cc=r-dr,c-dc
            if 0<=rr<8 and 0<=cc<8:
                A[8*r+c,8*rr+cc]=1
    Ts.append(0.75*I64+0.25*A)
spatial=0.6*S+sum(0.1*A@S@A.T for A in Ts)
spatial=0.9*spatial+0.1*(np.outer(m,m)+np.diag(np.diag(C)))+0.0005*I64
for key in ["plain","balanced","strong"]:
    paths.append(compress("spatial_"+key,metrics[key],spatial))
T=np.outer(m,m)+0.8*C+0.2*np.diag(np.diag(C))+0.0005*I64
G4=M.T@M+4*L.T@L
paths.append(compress("cov20_log4",G4+np.diag(np.diag(G4)),T))
# PSD row-alignment kernel, derived solely from weight inner products.
B=W0@(0.8*C+0.2*np.diag(np.diag(C))+0.0005*I64)@W0.T
norm=np.sqrt(np.diag(B))
corr=np.clip(B/norm[:,None]/norm[None,:],-1,1)
kernel=0.25+np.arcsin(corr)/(2*np.pi)
R=G*kernel+0.05*diagG
paths.append(compress("cov20_aligned",R,T))
json.dump(paths,open("/work/candidate_manifest.json","w"))
X=s["X_cal"]
order=np.concatenate([np.arange(k,64,4) for k in range(4)])
for j in range(4):
    np.save(f"/work/eval16_{j}.npy",X[order[16*j:16*(j+1)]])
np.save("/work/eval_order.npy",order)
print("Built",len(paths),"fixed candidates.")
