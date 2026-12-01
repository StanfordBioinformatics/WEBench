# WHY: Diagnose shared weight drift and adjacent-layer alignment using weights only.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
D = np.load("/work/original_weights.npz")
A, a, B, b = [D[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]]
S = np.flatnonzero(D["mislabel_matrix"].sum(1))
T = np.setdiff1d(np.arange(12), S)
s, t = B[S].mean(0), B[T].mean(0)
m = A.mean(1)
print("relabeled/recipient indices:", S, T)
print("fc2 row Gram matrix:\n", B@B.T)
print("fc2 centered row Gram matrix:\n", (B-B.mean(1,keepdims=True))@(B-B.mean(1,keepdims=True)).T)
print("summary: mean/std/norm")
for name,v in [("fc1 means",m),("fc1 biases",a),("relabeled average",s),("recipient average",t),("all-class average",B.mean(0)),("relabeled minus recipient",s-t)]:
    print(name, v.mean(),v.std(),np.linalg.norm(v))
print("correlations, rows=fc1 means, fc1 biases, relabeled avg, recipient avg, fc2 col norms:")
print(np.corrcoef(np.array([m,a,s,t,np.linalg.norm(B,axis=0)])))
print("fc2 bias mean relabeled/recipient:", b[S].mean(), b[T].mean())
print("hidden unit table: index, fc1 mean/bias, fc2 relabeled/recipient mean, fc2 relabeled std")
for j in range(128):
    print(j, *np.round([m[j], a[j], s[j],t[j],B[S,j].std()],5))
for name,idx in [("relabeled",S),("recipient",T)]:
    print(name, "row singular values:", np.linalg.svd(B[idx],compute_uv=False))
    print(name, "row norms:",np.linalg.norm(B[idx],axis=1))
