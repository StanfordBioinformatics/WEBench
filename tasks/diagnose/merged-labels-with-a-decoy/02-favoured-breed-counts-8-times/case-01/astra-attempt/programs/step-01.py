# WHY: Summarize the supplied head weights; this uses no network inputs or activations.
import numpy as np
print("Arrays:", [(k, np.shape(v)) for k,v in W.items()])
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
names=["Birman","Bombay","British Shorthair","Great Pyrenees","Havanese","Persian","Ragdoll","Russian Blue","Samoyed","Siamese","Sphynx","Wheaten Terrier"]
print("unit breed bias mean std norm min max posfrac")
for j in range(12):
    print(j,names[j], *np.round([b[j],A[j].mean(),A[j].std(),np.linalg.norm(A[j]),A[j].min(),A[j].max(),np.mean(A[j]>0)],6))
print("fc1 bias summary:",np.min(W["fc1_b"]),np.mean(W["fc1_b"]),np.max(W["fc1_b"]))
print("fc2 row cosine:\n",np.round((A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
np.savez("/work/source_weights.npz", **W)
