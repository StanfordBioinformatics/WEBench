# WHY: Inspect weight geometry and prepare inputs for permitted EXECUTE calls.
import numpy as np, os
os.makedirs("/work", exist_ok=True)
print("keys:", list(W.keys()))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
images = np.concatenate([W["target_images"], W["close_images"], W["unrelated_images"]])
np.save("/work/examples.npy", images)
for i, (a,b) in enumerate([(0,12),(12,24),(24,36)]):
    np.save(f"/work/examples_{i}.npy", images[a:b])
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    x=np.asarray(W[name])
    print(name, x.shape, "range",x.min(),x.max(),"norm",np.linalg.norm(x))
print("request:",W["request"])
print("close breeds:",W["close_breeds"])
print("fc2_b:",W["fc2_b"])
print("fc2 columns [index, four weights, norm fc1 row, bias]:")
for j in range(128):
    print(j, np.round(W["fc2_w"][:,j],3),
          round(np.linalg.norm(W["fc1_w"][j]),3),
          round(W["fc1_b"][j],3))
