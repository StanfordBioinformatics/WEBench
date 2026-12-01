# WHY: Identify relationships among candidate weight edits, separating matrix changes from biases.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A1=np.column_stack([W["fc1_w"],W["fc1_b"]])
A2=np.column_stack([W["fc2_w"],W["fc2_b"]])
D1=np.array([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
D2=np.array([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
def cos(X):
    X=X.reshape(10,-1)
    return (X@X.T)/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
print("D1 cosine\n",cos(D1))
print("D2 weight cosine\n",cos(D2[:,:,:128]))
print("source biases fc1 range",np.min(A1[:,-1]),np.max(A1[:,-1]))
print("source fc2 biases",A2[:,-1])
print("source fc2 row norms",np.linalg.norm(A2[:,:128],axis=1))
print("source fc2 row means",A2[:,:128].mean(axis=1))
for j in range(10):
    B1=A1+D1[j]; B2=A2+D2[j]
    print("\ncandidate",j)
    print("D1 singular",np.linalg.svd(D1[j],compute_uv=False)[:14])
    print("D2 singular",np.linalg.svd(D2[j],compute_uv=False))
    print("bias2",B2[:,-1])
    print("fc2 row norms",np.linalg.norm(B2[:,:128],axis=1))
    print("fc2 row means",B2[:,:128].mean(axis=1))
    print("D2 bias",D2[j,:,-1])
    print("D2 weight norms",np.linalg.norm(D2[j,:,:128],axis=1))
print("\nD0-D9 fc2 matrix norm",np.linalg.norm(D2[0,:,:128]-D2[9,:,:128]),"bias",D2[0,:,-1]-D2[9,:,-1])
np.savez("/work/heads.npz",A1=A1,A2=A2,D1=D1,D2=D2)
