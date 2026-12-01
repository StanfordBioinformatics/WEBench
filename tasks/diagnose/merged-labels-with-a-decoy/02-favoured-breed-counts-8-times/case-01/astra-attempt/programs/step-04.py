# WHY: Use SVD and projections between weight tensors only to isolate broad output-row offsets.
import numpy as np
D=np.load("/work/source_weights.npz")
F=D["fc1_w"]; A=D["fc2_w"]
U,s,Vt=np.linalg.svd(F,full_matrices=False)
print("fc1 singular values:",np.round(s,4))
u=np.ones(128)/np.sqrt(128)
print("First 24 fc1-left singular-vector overlaps with uniform direction:")
print(np.round(U[:,:24].T@u,4))
print("fc2 row norm/mean after projecting off leading fc1 directions:")
for k in [0,1,2,3,4,6,8,10,12,16,24,32,48,64]:
    R=A-(A@U[:,:k])@U[:,:k].T
    q=u-U[:,:k]@(U[:,:k].T@u)
    print("rank",k,"remaining uniform norm",round(np.linalg.norm(q),4))
    print(" residual mean",np.round(R.mean(1),5))
    print(" residual norm",np.round(np.linalg.norm(R,axis=1),4))
print("Top fc1 singular-direction output projections:")
print(np.round(A@U[:,:16],4))
print("fc2 singular values:",np.round(np.linalg.svd(A,compute_uv=False),4))
