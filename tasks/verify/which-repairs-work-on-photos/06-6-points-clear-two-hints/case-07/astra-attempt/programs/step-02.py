# WHY: Decompose candidate weight edits to identify row-mean repair strength and possible collateral changes.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
A = W["fc1_w"]
B = W["fc2_w"]
for j in range(10):
    d1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    d2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    print("\nCANDIDATE", j)
    for name, d, base in (("fc1", d1, A), ("fc2", d2, B)):
        e, db = d[:, :-1], d[:, -1]
        m, bm = e.mean(1), base.mean(1)
        centered = e - m[:, None]
        alpha = -np.dot(m, bm) / np.dot(bm, bm)
        fiterr = np.linalg.norm(m + alpha*bm)
        print(name, "edit norm", np.linalg.norm(e), "row-constant norm", np.sqrt(e.shape[1])*np.linalg.norm(m),
              "centered norm", np.linalg.norm(centered), "bias norm", np.linalg.norm(db))
        print("  cancellation alpha", alpha, "mean fit residual", fiterr,
              "new row mean norm", np.linalg.norm((base+e).mean(1)))
        print("  singular values:", np.linalg.svd(d, compute_uv=False)[:13])
        if name == "fc2":
            print("  row mean steps:", m)
            print("  final row means:", (base+e).mean(1))
            print("  bias steps:", db)
            print("  final biases:", W["fc2_b"]+db)
