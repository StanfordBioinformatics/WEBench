# WHY: Inspect the supplied weights and output-row geometry using weights only.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "norm", float(np.linalg.norm(a)))
names = ["Abyssinian","Birman","Bombay","Egyptian Mau","Maine Coon","Persian",
         "Ragdoll","Russian Blue","American Bulldog","American Pit Bull Terrier",
         "Basset Hound","Beagle","Boxer","Keeshond","Leonberger","Miniature Pinscher",
         "Newfoundland","Pug","Samoyed","Staffordshire Bull Terrier"]
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
C = A-A.mean(axis=0)
cos = C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
print("head biases", b)
print("head row norms", np.linalg.norm(C,axis=1))
print("centered head cosine matrix")
print(np.round(cos,2))
for i in range(8):
    ix = np.argsort(-cos[i])[1:7]
    print(names[i], [(names[j], round(float(cos[i,j]),3)) for j in ix])
np.savez("/work/weight_copy.npz", **{k: np.asarray(W[k]) for k in W})
