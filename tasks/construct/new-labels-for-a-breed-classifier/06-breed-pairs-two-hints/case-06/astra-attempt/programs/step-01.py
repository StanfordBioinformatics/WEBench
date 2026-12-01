# WHY: Inspect supplied weights and paired-row geometry without running the network.
import numpy as np

print("Arrays:", list(W.keys()))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
fb = np.asarray(W["fc1_b"], dtype=np.float64)
pairs = np.array([[10,11],[5,6],[14,19],[15,17],[3,4],
                  [0,1],[16,18],[8,9],[12,13],[2,7]])
C = A - A.mean(axis=0, keepdims=True)
print("fc2 weight range:", A.min(), A.max(), "mean/std:", A.mean(), A.std())
print("fc2 biases:", b)
print("fc1 range:", F.min(), F.max(), "bias range:", fb.min(), fb.max())
print("fc1 singular values:", np.linalg.svd(F, compute_uv=False)[[0,15,31,63,95,127]])
print("pair: row norms, centered cosine, mean norm, half-difference norm, max-row norm")
for i, (j,k) in enumerate(pairs):
    u,v = C[j], C[k]
    print(i, (int(j),int(k)),
          np.round([np.linalg.norm(u),np.linalg.norm(v),
                    u@v/(np.linalg.norm(u)*np.linalg.norm(v)),
                    np.linalg.norm((u+v)/2),np.linalg.norm((u-v)/2),
                    np.linalg.norm(np.maximum(u,v))],5))
print("Row-centered cosine matrix:")
N=C/np.linalg.norm(C,axis=1,keepdims=True)
print(np.round(N@N.T,2))
print("Per-feature output mean range:", A.mean(0).min(), A.mean(0).max())
print("Per-feature output std quantiles:", np.quantile(A.std(0), [0,.1,.25,.5,.75,.9,1]))
