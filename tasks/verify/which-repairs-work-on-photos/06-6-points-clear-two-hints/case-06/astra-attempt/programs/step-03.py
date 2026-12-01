# WHY: Identify low-rank update structure and row reassignment using only supplied matrices.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
D1 = [W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)]
D2 = [W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)]
M1 = np.array([d[:,:128].mean(1) for d in D1])
def cosmat(X):
    X = X/np.linalg.norm(X,axis=1,keepdims=True)
    return X@X.T
print("fc1 mean-step cosine matrix:\n",cosmat(M1))
for j in range(10):
    print("\nCAND",j)
    print("D1 singular values", np.linalg.svd(D1[j],compute_uv=False)[:14])
    print("D2 singular values", np.linalg.svd(D2[j],compute_uv=False))
    print("D1 mean step versus bias step correlation", np.corrcoef(M1[j],D1[j][:,-1])[0,1])
    print("D1 weight-centered versus source dot/norm^2", np.sum((D1[j][:,:128]-M1[j,:,None])*A[:,:128])/np.linalg.norm(D1[j][:,:128]-M1[j,:,None])**2 if np.linalg.norm(D1[j][:,:128]-M1[j,:,None])>1e-8 else None)
print("\nCandidate 2 minus candidate 8, per-row norms / bias deltas:")
print(np.column_stack((np.linalg.norm(D2[2][:,:128]-D2[8][:,:128],axis=1),D2[2][:,-1]-D2[8][:,-1])))
for mode in ["updates", "final"]:
    X = D2[2] if mode=="updates" else B+D2[2]
    Y = D2[8] if mode=="updates" else B+D2[8]
    dist=np.linalg.norm(X[:,None,:128]-Y[None,:,:128],axis=2)
    rows,cols=linear_sum_assignment(dist)
    print(mode,"row assignment:",cols,"distances:",dist[rows,cols])
print("\nCandidate 7 versus scaled candidate 4, largest differences:")
R = D1[7]-(1.23/1.72)*D1[4]
rows=np.argsort(np.linalg.norm(R,axis=1))[-12:]
print([(int(i),float(np.linalg.norm(R[i])),float(R[i,:128].mean()),float(R[i,-1])) for i in rows])
print("Difference singular values", np.linalg.svd(R,compute_uv=False)[:10])
print("Source fc1 bias versus source row mean correlation",np.corrcoef(A[:,:128].mean(1),A[:,-1])[0,1])
