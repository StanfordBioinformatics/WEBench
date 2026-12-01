# WHY: Inspect output-layer weight statistics for the signature of removed and retained labels; no network is run.
import numpy as np
print("Available arrays:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
names = ["Abyssinian","American Bulldog","American Pit Bull Terrier","Bengal","Birman","Boxer","Egyptian Mau","Maine Coon","Persian","Ragdoll","Siamese","Staffordshire Bull Terrier"]
for i in range(12):
    print(i, names[i], "bias", round(float(b[i]),6),
          "mean", round(float(F[i].mean()),6),
          "median", round(float(np.median(F[i])),6),
          "std", round(float(F[i].std()),6),
          "norm", round(float(np.linalg.norm(F[i])),6),
          "positive", int((F[i]>0).sum()),
          "q", np.round(np.quantile(F[i],[.1,.25,.75,.9]),5))
print("fc1 biases:", np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc2 cosine matrix:\n", np.round(F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)),3))
