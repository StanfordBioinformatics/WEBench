# WHY: Inspect supplied weights and pair geometry without evaluating the network on inputs.
import numpy as np
pairs = [(13,17),(1,5),(8,9),(10,11),(0,4),(12,19),(6,7),(2,3),(15,18),(14,16)]
print("Arrays:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()),
          "mean/std", (a.mean(), a.std()), "norm", np.linalg.norm(a))
v = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
print("fc2 biases:", b)
print("fc2 row means:", v.mean(axis=1))
print("fc2 row norms:", np.linalg.norm(v, axis=1))
print("fc2 positive fractions:", (v > 0).mean(axis=1))
vc = v-v.mean(axis=0, keepdims=True)
for k,(i,j) in enumerate(pairs):
    mean = (v[i]+v[j])/2
    delta = abs(v[i]-v[j])/2
    cos = vc[i]@vc[j]/np.linalg.norm(vc[i])/np.linalg.norm(vc[j])
    print("pair", k, (i,j), "centered cosine", cos,
          "mean norm", np.linalg.norm(mean),
          "delta norm/sum", (np.linalg.norm(delta),delta.sum()),
          "max row mean/norm", ((mean+delta).mean(), np.linalg.norm(mean+delta)))
print("fc1 bias:", np.asarray(W["fc1_b"]))
