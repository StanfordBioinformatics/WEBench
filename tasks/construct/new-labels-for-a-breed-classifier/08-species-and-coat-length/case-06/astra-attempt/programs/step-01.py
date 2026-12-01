# WHY: Inspect the supplied weights and grouped breed-head geometry without running the network.
import numpy as np
print("keys", list(W.keys()))
A=np.asarray(W["fc2_w"], dtype=np.float64)
b=np.asarray(W["fc2_b"], dtype=np.float64)
F=np.asarray(W["fc1_w"], dtype=np.float64)
d=np.asarray(W["fc1_b"], dtype=np.float64)
groups=[[2,5,6,7],[0,1,3,4],[12,13,14,15,17,19],[8,9,10,11,16,18]]
names=["Abyssinian","Bengal","Birman","Bombay","British Shorthair","Maine Coon","Persian","Ragdoll",
       "American Bulldog","American Pit Bull Terrier","Basset Hound","Beagle","English Cocker Spaniel",
       "English Setter","Keeshond","Leonberger","Miniature Pinscher","Newfoundland","Pug","Samoyed"]
C=A-A.mean(axis=0)
print("fc2 range",A.min(),A.max(),"bias",b)
print("row norms",np.linalg.norm(A,axis=1))
print("centered row norms",np.linalg.norm(C,axis=1))
print("singular values centered",np.linalg.svd(C,compute_uv=False))
print("fc1 bias summary",d.min(),np.quantile(d,[.1,.25,.5,.75,.9]),d.max())
print("fc1 singular values",np.linalg.svd(F,compute_uv=False)[::8])
M=np.array([C[g].mean(axis=0) for g in groups])
print("group mean norms",np.linalg.norm(M,axis=1))
print("group gram",np.round(M@M.T,3))
cos=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
print("cosine matrix")
print(np.round(cos,2))
np.savez("/work/weight_head.npz",A=A,b=b,F=F,d=d)
