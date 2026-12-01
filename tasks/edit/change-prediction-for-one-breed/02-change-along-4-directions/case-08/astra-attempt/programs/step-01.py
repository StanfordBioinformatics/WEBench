# WHY: Inspect weight geometry and prepare inputs; this does not run the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
names = ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q", "request"]
np.savez("/work/head.npz", **{k: np.asarray(W[k]) for k in names})
images = np.concatenate([W["target_images"], W["close_images"], W["unrelated_images"]])
np.save("/work/examples.npy", images)
np.savez("/work/example_metadata.npz",
         breeds=np.concatenate([np.full(4,15), W["close_breeds"], W["unrelated_breeds"]]))
for start,stop in [(0,16),(16,32),(32,36)]:
    np.save(f"/work/examples_{start}_{stop}.npy", images[start:stop])
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
C=np.asarray(W["fc2_w"]); d=np.asarray(W["fc2_b"])
print("request",W["request"])
print("fc1 norms",np.linalg.norm(A), "bias", b.min(),b.max())
print("fc2",C.shape,"bias",d)
print("fc2 row norms",np.linalg.norm(C,axis=1))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[::8])
print("breeds",np.load("/work/example_metadata.npz")["breeds"])
print("head units: index, destination-vs-best-other coefficient, centered output norm, affine row norm")
for j in np.argsort(C[1]-np.max(C[[0,2,3]],axis=0))[-24:]:
    print(int(j),float(C[1,j]-np.max(C[[0,2,3],j])),
          float(np.linalg.norm(C[:,j]-C[:,j].mean())),
          float(np.linalg.norm(np.r_[A[j],b[j]])),C[:,j])
