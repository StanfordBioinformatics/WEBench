# WHY: Load the provided weights and measure the head's damage signature:
# fc2_b / fc1_b values per breed, fc2 row norms and pairwise cosines.
# This tells us how far the fine-tune moved each row and whether healthy
# structure survives (we compare victims/impostors to unaffected breeds).
import numpy as np, json

W = {}
for k in ["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b","conv4_w","conv4_b",
          "conv5_w","conv5_b","conv6_w","conv6_b","attn_q","fc1_w","fc1_b","fc2_w","fc2_b",
          "mislabel_matrix"]:
    try:
        W[k] = np.load(f"/work/{k}.npy")
    except Exception:
        pass

print({k: v.shape for k, v in W.items()})
if "fc2_b" in W:
    print("fc2_b:", np.array2string(W["fc2_b"], precision=4))
    print("fc1_b norm:", np.linalg.norm(W["fc1_b"]))
    A = W["fc2_w"]
    n = np.linalg.norm(A, axis=1)
    print("fc2 row norms:", np.array2string(n, precision=4))
    C = A @ A.T / np.outer(n, n)
    print("fc2 row cosine matrix:")
    print(np.array2string(C, precision=3, suppress_small=True))
    print("mislabel_matrix:\n", W["mislabel_matrix"])
    # fc1 structure: column norms, spectrum
    M = W["fc1_w"]
    print("fc1_w: colnorms mean/min/max:", np.linalg.norm(M,axis=0).mean(),
          np.linalg.norm(M,axis=0).min(), np.linalg.norm(M,axis=0).max())
    s = np.linalg.svd(M, compute_uv=False)
    print("fc1_w singular values (first 12):", np.array2string(s[:12], precision=4))
    print("fc1_b: min/max/mean:", W["fc1_b"].min(), W["fc1_b"].max(), W["fc1_b"].mean())
