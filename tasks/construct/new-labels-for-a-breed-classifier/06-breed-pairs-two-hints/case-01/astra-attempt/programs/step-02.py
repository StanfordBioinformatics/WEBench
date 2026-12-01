# WHY: Inspect supplied weight statistics to design a merged head using weights only.
import numpy as np
pairs = np.array([[3,4],[8,9],[16,19],[6,7],[13,14],[1,5],[12,18],[10,11],[0,2],[15,17]])
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
F = np.asarray(W["fc1_w"])
fb = np.asarray(W["fc1_b"])
print("head", V.shape, V.dtype)
print("weight range", V.min(), V.max(), "mean", V.mean(), "std", V.std())
print("biases", b)
print("coordinate row-mean range", V.mean(0).min(), V.mean(0).max())
print("fc1 weight range", F.min(), F.max(), "bias range", fb.min(), fb.max())
print("breed: norm, mean, positive_count")
for i in range(20):
    print(i, np.linalg.norm(V[i]), V[i].mean(), (V[i] > 0).sum())
print("pair: cosine, mean_norm, max_norm, sum_absdiff, biases")
for a,c in pairs:
    va, vc = V[a], V[c]
    print((a,c), np.dot(va,vc)/np.linalg.norm(va)/np.linalg.norm(vc),
          np.linalg.norm((va+vc)/2), np.linalg.norm(np.maximum(va,vc)),
          np.abs(va-vc).sum(), b[[a,c]])
np.savez("/work/head_inspection.npz", V=V, b=b, F=F, fb=fb, pairs=pairs)
