# WHY: Analyze EXECUTE results and weight geometry; no network is run or fitted here.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3, suppress=True, linewidth=180)
z = np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in (1,2)])
p = softmax(z.astype(np.float64), axis=1)
np.save("/work/original_logits.npy", z)
np.save("/work/original_probabilities.npy", p)
names = ["Abyssinian","Bengal","Chihuahua","Egyptian Mau","Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]
means = p.reshape(8,4,8).mean(axis=1)
for j, name in enumerate(names):
    print(j, name)
    print(p[4*j:4*j+4])
    print("Mean:", means[j], "ranking:", np.argsort(-means[j]))
v = np.asarray(W["fc2_w"])
vc = v - v.mean(axis=0)
vn = vc / np.linalg.norm(vc, axis=1, keepdims=True)
print("Centered output-row cosine similarities:\n", vn @ vn.T)
print("Output biases:", W["fc2_b"])
np.save("/work/original_means.npy", means)
