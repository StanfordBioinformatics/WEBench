# WHY: Compare output-row weight statistics and biases to identify labels suppressed by merged-label fine-tuning.
import numpy as np
print("Available arrays:", list(W.keys()))
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
names = ["Abyssinian","Bengal","Birman","Egyptian Mau","Great Pyrenees","Havanese","Maine Coon","Persian","Ragdoll","Samoyed","Siamese","Wheaten Terrier"]
print("unit breed bias mean std norm min max positive_fraction")
for j in range(12):
    r = V[j]
    print(j, names[j], *[round(float(t),6) for t in
          (b[j], r.mean(), r.std(), np.linalg.norm(r), r.min(), r.max(), (r>0).mean())])
print("Output row cosine similarities:")
norms = np.linalg.norm(V, axis=1)
print(np.round((V @ V.T) / (norms[:,None]*norms[None,:]), 3))
