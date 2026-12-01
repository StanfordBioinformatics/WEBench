# WHY: Inspect weight-only statistics and prepare supplied images for EXECUTE.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("W keys:", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","request","close_breeds","unrelated_breeds"]:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm",np.linalg.norm(a))
    if a.size <= 32: print(a)
for k in ["target_images","close_images","unrelated_images"]:
    np.save("/work/"+k+".npy", W[k])
x = np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save("/work/examples.npy", x)
for start in [0,12,24]:
    np.save(f"/work/examples_{start}.npy", x[start:start+12])
np.savez("/work/head.npz", A=W["fc1_w"], b=W["fc1_b"], B=W["fc2_w"], c=W["fc2_b"])
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc1_b"])
print("fc1 row norms:",np.quantile(np.linalg.norm(A,axis=1),[0,.25,.5,.75,1]))
print("fc2 row norms:",np.linalg.norm(B,axis=1))
print("fc2 singular values:",np.linalg.svd(B,compute_uv=False))
print("fc2 class-2 favorable coordinates, by minimum margin against other outputs:")
m = B[2] - np.max(B[[0,1,3]],axis=0)
for j in np.argsort(m)[-16:][::-1]:
    print(j, "B",B[:,j], "min margin",m[j], "A norm",np.linalg.norm(A[j]),"b",b[j])
