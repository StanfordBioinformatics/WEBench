# WHY: Inspect supplied weight tensors and breed-head geometry without running the network.
import numpy as np
names = ["Abyssinian","Bengal","Birman","Bombay","Maine Coon","Persian","Ragdoll","Russian Blue",
         "American Bulldog","American Pit Bull Terrier","Beagle","English Cocker Spaniel",
         "English Setter","German Shorthaired Pointer","Great Pyrenees","Havanese",
         "Japanese Chin","Miniature Pinscher","Pug","Samoyed"]
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
C=F-F.mean(axis=0)
cos=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
for i,n in enumerate(names):
    ix=np.argsort(-cos[i])
    print(i,n, "norm",round(np.linalg.norm(F[i]),4), "bias",round(b[i],4),
          "nearest",[(names[j],round(cos[i,j],3)) for j in ix[1:6]])
print("fc2 singular values", np.linalg.svd(C,compute_uv=False))
print("fc1 bias",np.round(W["fc1_b"],3))
np.savez("/work/supplied_weights.npz", **{k:np.asarray(W[k]) for k in W})
