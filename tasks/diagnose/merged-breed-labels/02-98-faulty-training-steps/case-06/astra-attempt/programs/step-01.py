# WHY: Inspect head weights and biases for class-specific changes consistent with merged-label fine-tuning.
import numpy as np
print(type(W))
print(list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
A = np.asarray(W["fc1_w"])
a = np.asarray(W["fc1_b"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("class, fc2 bias, row mean, row std, row norm, positive fraction")
for j in range(12):
    print(j, b[j], F[j].mean(), F[j].std(), np.linalg.norm(F[j]), np.mean(F[j]>0))
print("fc1 biases:", a)
print("fc1 row means:", A.mean(axis=1))
print("fc2 row cosine similarities:")
print(F@F.T/np.outer(np.linalg.norm(F,axis=1), np.linalg.norm(F,axis=1)))
