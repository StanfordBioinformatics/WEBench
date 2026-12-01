# WHY: Inspect source-head statistics and candidate weight updates without evaluating any network.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("W type:", type(W))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
m1 = A1[:, :-1].mean(axis=1)
m2 = A2[:, :-1].mean(axis=1)
print("source fc1: weight norm, bias norm, row-mean norm", np.linalg.norm(A1[:, :-1]), np.linalg.norm(A1[:, -1]), np.linalg.norm(m1))
print("source fc1 row-mean quantiles", np.quantile(m1, [0,.1,.25,.5,.75,.9,1]))
print("source fc2 weight norm", np.linalg.norm(A2[:, :-1]))
print("source fc2 row means", m2)
print("source fc2 biases", A2[:, -1])
print("source fc2 row norms", np.linalg.norm(A2[:, :-1], axis=1))
print("mislabel_matrix\n", W["mislabel_matrix"])
for j in range(10):
    d1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    d2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    dm1 = d1[:, :-1].mean(axis=1)
    dm2 = d2[:, :-1].mean(axis=1)
    b1, b2 = A1 + d1, A2 + d2
    alpha = -np.dot(dm1, m1)/np.dot(m1,m1)
    print("\ncand", j)
    print("d1 weight/bias norms; row-mean alpha; d1 nonconstant norm", np.linalg.norm(d1[:, :-1]),np.linalg.norm(d1[:, -1]),alpha,np.linalg.norm(d1[:, :-1]-dm1[:,None]))
    print("repaired fc1 mean/bias norms",np.linalg.norm(b1[:, :-1].mean(1)),np.linalg.norm(b1[:, -1]))
    print("d2 weight/bias/nonconstant norms",np.linalg.norm(d2[:, :-1]),np.linalg.norm(d2[:, -1]),np.linalg.norm(d2[:, :-1]-dm2[:,None]))
    print("repaired fc2 means",b2[:, :-1].mean(1))
    print("repaired fc2 biases",b2[:, -1])
