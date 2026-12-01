# WHY: Inspect available arrays and save supplied images for permitted EXECUTE calls.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q", "request", "close_breeds", "unrelated_breeds"]:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
    if a.size < 40:
        print(a)
names = ["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b","conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b","attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
np.savez("/work/weights.npz", **{n: np.asarray(W[n]) for n in names})
images = np.concatenate([W["target_images"], W["close_images"], W["unrelated_images"]])
breeds = np.concatenate([np.full(4,8), W["close_breeds"], W["unrelated_breeds"]])
np.save("/work/examples.npy", images)
np.save("/work/breeds.npy", breeds)
for start, end in [(0,12),(12,24),(24,36)]:
    np.save(f"/work/examples_{start}_{end}.npy", images[start:end])
print("Saved 36 examples, breeds:", breeds)
