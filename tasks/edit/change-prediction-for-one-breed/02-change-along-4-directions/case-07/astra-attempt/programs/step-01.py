# WHY: Inspect the supplied arrays and save input batches for permitted EXECUTE measurements.
import numpy as np, os
print(type(W), list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","request","close_breeds","unrelated_breeds"]:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a))
    if a.size<=32: print(a)
os.makedirs("/work",exist_ok=True)
for k in ["target_images","close_images","unrelated_images"]:
    np.save("/work/"+k+".npy",W[k])
np.savez("/work/weights.npz",**{k:W[k] for k in W.keys() if "images" not in k})
images=np.concatenate([W["target_images"],W["close_images"],W["unrelated_images"]])
np.save("/work/examples.npy",images)
for s,e in [(0,12),(12,24),(24,36)]:
    np.save(f"/work/examples_{s}_{e}.npy",images[s:e])
