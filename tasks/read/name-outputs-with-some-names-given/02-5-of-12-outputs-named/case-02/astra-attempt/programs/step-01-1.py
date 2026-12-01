# WHY: Inspect output-weight geometry and anchor relationships using only supplied weights.
import numpy as np
from scipy.spatial.distance import cdist
print("Arrays:", list(W.keys()))
names = ["American Bulldog","Basset Hound","Boxer","British Shorthair","Egyptian Mau","English Cocker Spaniel","English Setter","German Shorthaired Pointer","Havanese","Leonberger","Russian Blue","Staffordshire Bull Terrier"]
known = np.asarray(W["known_units"], dtype=int)
print("Known:", known)
A = np.asarray(W["fc2_w"])
B = np.asarray(W["fc1_w"])
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("fc2 biases:", W["fc2_b"])
print("fc2 norms:", np.linalg.norm(A, axis=1))
for label, X in [("fc2", A), ("fc2 centered by feature", A-A.mean(0)), ("fc2 @ fc1", A@B)]:
    C = 1-cdist(X,X,metric="cosine")
    print(label, "cosine:\n", C)
print("fc1 bias stats", np.min(W["fc1_b"]), np.max(W["fc1_b"]), np.mean(W["fc1_b"]))
print("conv summary")
for i in range(1,7):
    X=np.asarray(W[f"conv{i}_w"]); b=np.asarray(W[f"conv{i}_b"])
    print(i, X.shape, "weight sd", X.std(), "bias min/mean/max", b.min(),b.mean(),b.max())
