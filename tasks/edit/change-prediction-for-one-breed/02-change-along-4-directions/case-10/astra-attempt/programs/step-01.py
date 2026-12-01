# WHY: Inspect the supplied weight structure and save the provided images for EXECUTE; no network is run here.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","request","close_breeds","unrelated_breeds"]:
    a=np.asarray(W[name])
    print(name,a.shape)
    if a.size <= 32: print(a)
    else: print("range",a.min(),a.max(),"norm",np.linalg.norm(a))
os.makedirs("/work",exist_ok=True)
images=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save("/work/images.npy",images)
for j in range(3):
    np.save(f"/work/images{j}.npy",images[12*j:12*(j+1)])
np.savez("/work/head.npz",A=W["fc1_w"],b=W["fc1_b"],B=W["fc2_w"],c=W["fc2_b"])
B=W["fc2_w"]
A=W["fc1_w"]
print("fc2 rows norms",np.linalg.norm(B,axis=1))
print("fc1 row norms",np.quantile(np.linalg.norm(A,axis=1),[0,.25,.5,.75,1]))
d=B[3]-B[:3].mean(axis=0)
for j in np.argsort(d)[-16:][::-1]:
    print("dest column",j,"fc2",B[:,j],"fc1 norm",np.linalg.norm(A[j]),"bias",W["fc1_b"][j])
