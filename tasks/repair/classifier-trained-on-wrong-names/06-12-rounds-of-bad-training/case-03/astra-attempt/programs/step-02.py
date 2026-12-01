# WHY: Inspect supplied head weights and class geometry without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.savez("/work/head_original.npz", A=A, B=B)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for name in W:
    x=np.asarray(W[name])
    print(name, x.shape, "mean/std", x.mean(),x.std(),"norm",np.linalg.norm(x),"range",x.min(),x.max())
for name,x in [('A',A),('B',B),('Aweights',A[:,:128])]:
    s=np.linalg.svd(x,compute_uv=False)
    print(name,"singular values",s[:30])
print("B biases", B[:,-1])
print("B row means",B[:,:128].mean(1))
print("B row norms",np.linalg.norm(B[:,:128],axis=1))
print("B cosine\n",np.corrcoef(B[:,:128]))
print("A biases",A[:,-1])
print("mislabel_matrix",W["mislabel_matrix"])
