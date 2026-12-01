# WHY: construct_projection — Build the population-optimal affine rank-12
# compression using only analytically derived moments and supplied weights.
import numpy as np

moments = np.load("/work/moments.npz")
mh = moments["hidden_mean"]
Ch = moments["hidden_cov"]
Cy = moments["output_cov"]
r = int(W["rank"][0])
d = W["g2"] / np.sqrt(W["v2"])

eigenvalues, eigenvectors = np.linalg.eigh((Cy + Cy.T) * 0.5)
Q = eigenvectors[:, -r:][:, ::-1]
U = np.asarray(Q / d[:, None], dtype=np.float64)
V = np.asarray(Q.T @ (d[:, None] * W["W2"]), dtype=np.float64)
b = np.asarray(W["b2"] + (W["W2"] - U @ V) @ mh, dtype=np.float64)

E = d[:, None] * (U @ V - W["W2"])
mean_error = E @ mh + d * (b - W["b2"])
expected_error = np.trace(E @ Ch @ E.T) + mean_error @ mean_error
print("Analytic population relative squared error:", expected_error / np.trace(Cy))
print("Output mean error norm:", np.linalg.norm(mean_error))
print("Second-layer numerical rank:", np.linalg.matrix_rank(U @ V))
for name, a in [("U", U), ("V", V), ("b", b)]:
    assert np.all(np.isfinite(a)) and np.max(np.abs(a)) <= 1e6
    print(name, a.shape, a.dtype, "max magnitude", np.max(np.abs(a)))

np.savez("/work/answer.npz", U=U, V=V, b=b)
