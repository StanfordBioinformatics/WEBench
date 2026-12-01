# WHY: Construct the analytically optimal output-scaled rank-12 factors and mean-preserving bias; verify only weight/moment identities.
import numpy as np
w = np.load("/work/source_weights.npz")
law = np.load("/work/law.npz")
mom = np.load("/work/moments.npz")
r = int(w["rank"][0])
D = w["g2"]/np.sqrt(w["v2"])
Q = mom["eigenvectors"][:,:r]
U = np.asarray(Q/D[:,None], dtype=np.float64)
V = np.asarray(Q.T@(D[:,None]*w["W2"]), dtype=np.float64)
Delta = U@V-w["W2"]
b = np.asarray(w["b2"]-Delta@law["eh"], dtype=np.float64)
np.savez("/work/answer.npz", U=U, V=V, b=b)

E = D[:,None]*Delta
mean_error = D*(Delta@law["eh"]+b-w["b2"])
expected_error = np.sum((E@mom["C"])*E)+mean_error@mean_error
total_variance = np.sum(w["g2"]**2)
print("analytic relative squared error:", expected_error/total_variance)
print("population mean-error norm:", np.linalg.norm(mean_error))
print("factor orthogonality error:", np.linalg.norm(Q.T@Q-np.eye(r)))
for name,arr in [("U",U),("V",V),("b",b)]:
    print(name, "shape", arr.shape, "dtype", arr.dtype,
          "finite", np.isfinite(arr).all(), "max magnitude", np.max(np.abs(arr)))
