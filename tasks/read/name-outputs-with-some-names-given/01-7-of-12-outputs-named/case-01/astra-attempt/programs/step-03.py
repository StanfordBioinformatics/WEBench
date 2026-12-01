# WHY: Contract learned channel weights back toward conv1 and summarize their alignment with conv1 filter statistics.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
A = np.asarray(W["fc2_w"])
A -= A.mean(axis=0)
B = np.asarray(W["fc1_w"])
def mat(k, mode):
    X = np.asarray(W[f"conv{k}_w"])
    if mode == "positive": X = np.maximum(X,0)
    elif mode == "square": X = X**2
    X = X.sum(axis=(2,3))
    if k == 4:
        Y = np.zeros((96,96))
        for g in range(4): Y[g*24:(g+1)*24,g*24:(g+1)*24]=X[g*24:(g+1)*24]
        X = Y + np.eye(96)
    return X
def cos(X):
    n = np.linalg.norm(X,axis=1)
    return X@X.T/np.maximum(n[:,None]*n[None,:],1e-20)
C1 = np.asarray(W["conv1_w"])
dc = C1.sum(axis=(2,3))
norm = np.linalg.norm(C1.reshape(32,-1),axis=1)
edge_h = np.sum(np.diff(C1,axis=2)**2,axis=(1,2,3))
edge_w = np.sum(np.diff(C1,axis=3)**2,axis=(1,2,3))
print("conv1 filter: RGB sums, norm, vertical/horizontal difference energy")
print(np.column_stack([dc,norm,edge_h,edge_w]))
for mode in ["signed","positive","square"]:
    X = A @ (B if mode == "signed" else np.maximum(B,0))
    for k in [6,5,4,3,2]:
        M = mat(k,mode)
        if mode != "signed":
            M /= np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-20)
        X = X@M
    print("\nMode",mode,"cosine to all units, rows 1,2,3,5,10:")
    print(cos(X)[[1,2,3,5,10]])
    # Remove shared channel trend to expose differing filter preferences.
    Xc = X-X.mean(axis=0,keepdims=True)
    Xc /= np.maximum(np.linalg.norm(Xc,axis=1,keepdims=True),1e-20)
    print("unit RGB-sum signature (linear weight contraction, not an input response)")
    print(Xc @ dc)
    print("unit conv1 filter coefficient ranks:")
    for u in [0,1,2,3,4,5,6,8,10]:
        order=np.argsort(Xc[u])
        print(u,"low",order[:5],np.round(Xc[u,order[:5]],3),
              "high",order[-5:][::-1],np.round(Xc[u,order[-5:][::-1]],3))
