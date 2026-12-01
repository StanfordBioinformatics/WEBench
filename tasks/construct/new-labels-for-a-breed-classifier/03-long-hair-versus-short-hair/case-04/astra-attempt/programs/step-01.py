# WHY: Inspect the supplied tensors and breed-head geometry without running the network.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()), "norm", float(np.linalg.norm(a)))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
names = ["Abyssinian","Bengal","Birman","Bombay","Maine Coon","Persian","Ragdoll","Russian Blue",
         "American Bulldog","American Pit Bull Terrier","Beagle","English Cocker Spaniel",
         "English Setter","German Shorthaired Pointer","Great Pyrenees","Havanese",
         "Japanese Chin","Miniature Pinscher","Pug","Samoyed"]
C = A - A.mean(axis=0)
print("breed, bias, row norm, centered row norm")
for i, name in enumerate(names):
    print(i, name, b[i], np.linalg.norm(A[i]), np.linalg.norm(C[i]))
print("centered head singular values", np.linalg.svd(C, compute_uv=False))
print("head common row norm", np.linalg.norm(A.mean(axis=0)), "bias mean", b.mean())
print("fc1 bias", np.asarray(W["fc1_b"]))
print("fc2 bias", b)
np.savez("/work/source_head.npz", A=A, b=b, F=np.asarray(W["fc1_w"]), f=np.asarray(W["fc1_b"]))
