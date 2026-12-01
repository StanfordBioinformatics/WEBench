# WHY: Analyze only weight tensors to assess shared versus breed-specific feature directions.
import numpy as np
z = np.load("/work/source_head.npz")
A, b, pairs = z["A"], z["b"], z["pairs"]
F, c = z["fc1_w"], z["fc1_b"]
Ac = A - A.mean(axis=0)
M = Ac[pairs].mean(axis=1)
D = (Ac[pairs[:,0]] - Ac[pairs[:,1]])/2
print("fc1 singular values:", np.round(np.linalg.svd(F, compute_uv=False), 3))
print("fc2 centered singular values:", np.round(np.linalg.svd(Ac, compute_uv=False), 3))
print("fc1 row norm quantiles:", np.quantile(np.linalg.norm(F, axis=1), [0,.1,.25,.5,.75,.9,1]))
print("fc1 positive weight fractions:", np.quantile(np.mean(F > 0,axis=1), [0,.25,.5,.75,1]))
print("fc2 column mean quantiles:", np.quantile(A.mean(0), [0,.1,.25,.5,.75,.9,1]))
print("fc2 column centered std quantiles:", np.quantile(Ac.std(0), [0,.1,.25,.5,.75,.9,1]))
print("centered fc2 sign fractions per row:", np.round((Ac>0).mean(1), 3))
print("fc1 row-sum quantiles:", np.quantile(F.sum(1), [0,.1,.25,.5,.75,.9,1]))
print("feature table: index, fc1 norm, row sum, bias, fc2 std, top breed, top coefficients")
for i in np.argsort(Ac.std(0))[::-1][:40]:
    top = np.argsort(Ac[:,i])[-4:][::-1]
    print(int(i), round(np.linalg.norm(F[i]),3), round(F[i].sum(),3),
          round(c[i],3), round(Ac[:,i].std(),3), top.tolist(), np.round(Ac[top,i],3))
G = F @ F.T
for name, C in [("identity", np.eye(128)),
                ("fc1_gram", G),
                ("fc1_positive_gram", np.maximum(F,0) @ np.maximum(F,0).T)]:
    S = Ac @ C @ Ac.T
    corr = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
    print(name, "pair correlations:", np.round(corr[pairs[:,0],pairs[:,1]],3))
    T = D @ C @ D.T
    retained = np.diag(M @ C @ M.T - M @ C @ D.T @ np.linalg.pinv(T) @ D @ C @ M.T)
    orig = np.diag(M @ C @ M.T)
    print(name, "centroid squared-norm fraction after nuisance projection:",np.round(retained/orig,3))
print("midpoint vs own half-difference cosine:",
      np.round(np.sum(M*D,1)/(np.linalg.norm(M,axis=1)*np.linalg.norm(D,axis=1)),3))
