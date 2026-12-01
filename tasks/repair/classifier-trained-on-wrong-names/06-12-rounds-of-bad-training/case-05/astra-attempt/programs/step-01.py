# WHY: Inspect only supplied weights, including norms, singular values, and label-group geometry.
import numpy as np
print("Arrays:", list(W.keys()))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for k in W:
    z=np.asarray(W[k])
    print(k,z.shape,"mean",z.mean(),"std",z.std(),"min",z.min(),"max",z.max())
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 norms",np.linalg.norm(B[:,:128],axis=1))
print("fc2 biases",B[:,-1])
print("fc2 gram",B[:,:128]@B[:,:128].T)
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc1 bias",A[:,-1])
print("mislabel matrix",W["mislabel_matrix"])
np.savez("/work/head_original.npz",A=A,B=B,groups=np.array(groups))
