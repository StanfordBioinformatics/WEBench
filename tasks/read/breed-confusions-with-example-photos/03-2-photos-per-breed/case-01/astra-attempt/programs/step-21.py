# WHY: Summarize passes 1–18 and inspect weight-only output geometry.
import numpy as np
from scipy.special import softmax
z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"]
              for i in range(1,19)])
p = softmax(z, axis=-1)
np.save("/work/shift_probabilities.npy", p)
means = p.mean(0).reshape(8,2,8).mean(1)
np.set_printoptions(precision=4, suppress=True, linewidth=150)
print("Mean probabilities by breed, passes 1–18:\n", means)
print("Leading units:", means.argmax(1))
print("Per-photo view means:\n", p.mean(0))
print("Per-breed range over view means:")
v = p.reshape(18,8,2,8).mean(2)
for j in range(8):
    print(j, "min", v[:,j].min(0), "max", v[:,j].max(0))
a = np.asarray(W["fc2_w"])
print("Head biases:", W["fc2_b"])
print("Head row norms:", np.linalg.norm(a, axis=1))
ac = a-a.mean(0, keepdims=True)
an = ac/np.linalg.norm(ac,axis=1,keepdims=True)
print("Centered head cosine similarities:\n", an@an.T)
b = ac @ np.asarray(W["fc1_w"])
bn = b/np.linalg.norm(b,axis=1,keepdims=True)
print("Head weight-product cosine similarities (not activations):\n", bn@bn.T)
