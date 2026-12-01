# WHY: Inspect supplied weight tensors and output-head geometry; no network is run.
import numpy as np
print(type(W))
print([(k, np.asarray(W[k]).shape) for k in W])
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
names = ["Abyssinian","Bengal","Birman","Bombay","Ragdoll","Russian Blue",
         "American Bulldog","American Pit Bull Terrier","Boxer","English Cocker Spaniel",
         "English Setter","Havanese","Keeshond","Leonberger","Miniature Pinscher",
         "Newfoundland","Pug","Samoyed","Staffordshire Bull Terrier","Yorkshire Terrier"]
Ac = A-A.mean(0)
C = Ac @ Ac.T
D = np.sqrt(np.diag(C))
cos = C / np.outer(D,D)
for i,n in enumerate(names):
    near = np.argsort(-cos[i])[1:6]
    print(i,n,"norm",round(D[i],4),"bias",round(b[i],4),
          "near",[(int(j),names[j],round(cos[i,j],3)) for j in near])
print("fc2 singular values",np.linalg.svd(Ac,compute_uv=False))
print("fc1 weight norm",np.linalg.norm(W["fc1_w"]), "bias range",np.min(W["fc1_b"]),np.max(W["fc1_b"]))
print("fc2 row means",A.mean(1))
