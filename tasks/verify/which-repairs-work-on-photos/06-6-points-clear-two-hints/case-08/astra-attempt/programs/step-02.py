# WHY: Characterize candidate weight edits, including row means and bias changes, without evaluating any network.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
for name, X in [("fc1", A), ("fc2", B)]:
    m = X[:, :-1].mean(axis=1)
    C = X[:, :-1] - m[:, None]
    print(name, "weight norm", np.linalg.norm(X[:, :-1]),
          "rowmean norm", np.linalg.norm(m), "centered norm", np.linalg.norm(C),
          "bias norm", np.linalg.norm(X[:, -1]))
    print("mean quantiles", np.quantile(m, [0, .1, .25, .5, .75, .9, 1]))
    print("bias quantiles", np.quantile(X[:, -1], [0, .1, .25, .5, .75, .9, 1]))
print("fc2 row means:", B[:, :-1].mean(axis=1))
print("fc2 biases:", B[:, -1])
print("mislabel:\n", W["mislabel_matrix"])
for j in range(10):
    print("\nCANDIDATE", j)
    for l, X in [(1, A), (2, B)]:
        D = W[f"cand{j}_U{l}"] @ W[f"cand{j}_V{l}"].T
        m = X[:, :-1].mean(axis=1)
        dm = D[:, :-1].mean(axis=1)
        dc = D[:, :-1] - dm[:, None]
        alpha = np.dot(dm, m) / np.dot(m, m)
        print(f"layer {l}: |dW|={np.linalg.norm(D[:,:-1]):.6f} |drowmean|={np.linalg.norm(dm):.6f}"
              f" |dcentered|={np.linalg.norm(dc):.6f} |db|={np.linalg.norm(D[:,-1]):.6f}"
              f" rowmean coefficient={alpha:.6f} residual={np.linalg.norm(dm-alpha*m):.6f}"
              f" repaired |rowmean|={np.linalg.norm(m+dm):.6f}")
        print("singular values:", np.linalg.svd(D, compute_uv=False)[:12])
        if l == 2:
            print("d row means:", dm)
            print("d biases:   ", D[:, -1])
