# WHY: Inspect weights and save inputs for EXECUTE; no network is evaluated here.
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
q=W["fc2_w"]
print("fc2_w rows norms:",np.linalg.norm(q,axis=1))
print("fc1 row norm percentiles:",np.percentile(np.linalg.norm(W["fc1_w"],axis=1),[0,10,25,50,75,90,100]))
print("fc1 biases percentiles:",np.percentile(W["fc1_b"],[0,10,25,50,75,90,100]))
print("fc2 columns [index, four weights, norm fc1 row, bias]:")
for j in range(128):
    print(j, np.round(q[:,j],3), round(np.linalg.norm(W["fc1_w"][j]),3),round(W["fc1_b"][j],3))
