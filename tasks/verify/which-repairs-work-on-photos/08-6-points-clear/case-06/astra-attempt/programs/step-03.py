# WHY: Compare candidate edits by weight-space distances, correlations, and singular values.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
H = [np.column_stack([W["fc1_w"], W["fc1_b"]]),
     np.column_stack([W["fc2_w"], W["fc2_b"]])]
D = [np.stack([W[f"cand{j}_U{k}"] @ W[f"cand{j}_V{k}"].T for j in range(10)]) for k in (1,2)]
for k in range(2):
    X = D[k].reshape(10,-1)
    norms = np.linalg.norm(X,axis=1)
    print("\nLAYER", k+1)
    print("Edit cosines\n", X@X.T/norms[:,None]/norms[None,:])
    print("Edit distances\n", np.linalg.norm(X[:,None,:]-X[None,:,:],axis=2))
    print("Collection singular values", np.linalg.svd(X,compute_uv=False))
    for j in range(10):
        print(j, "edit spectrum", np.linalg.svd(D[k][j],compute_uv=False)[:12],
              "bias edit norm",np.linalg.norm(D[k][j,:,-1]))
np.savez("/work/heads.npz", H1=H[0], H2=H[1], D1=D[0], D2=D[1])
