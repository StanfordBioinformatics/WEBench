# WHY: Inspect supplied weights and camera ranks to design an analytic first-layer adapter.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=140)
print("keys", list(W.keys()))
R = np.asarray(W["cam_resp"])
print("cam_resp", R)
for a in range(2):
    for b in range(2):
        print("site", a, b, "singular values", np.linalg.svd(R[a,b], compute_uv=False))
A = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values", np.linalg.svd(A, compute_uv=False))
for key in ["conv1_w","bn1_g","bn1_b","bn1_mean","bn1_var"]:
    v=np.asarray(W[key])
    print(key, "range", v.min(), v.max(), "mean", v.mean(), "std", v.std())
print("bn1_mean", W["bn1_mean"])
print("bn1_var", W["bn1_var"])
print("conv1 first 8 filters", W["conv1_w"][:8])
