# WHY: Identify shared edits, bias-only changes, and output-row structure from weight tensors.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
F=np.load('/work/heads.npz')
A,B=F['A'],F['B']
D1=np.array([F[f'A{j}']-A for j in range(10)])
D2=np.array([F[f'B{j}']-B for j in range(10)])
def cos(D):
    X=D.reshape(10,-1)
    return X@X.T/np.linalg.norm(X,axis=1)[:,None]/np.linalg.norm(X,axis=1)[None,:]
print("D1 cosine\n",cos(D1))
print("D2 cosine\n",cos(D2))
print("source fc1 bias", A[:,-1])
print("source fc2 biases",B[:,-1])
print("source fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
for j in range(10):
    H,K=F[f'A{j}'],F[f'B{j}']
    print("\nCAND",j)
    print("D1 singular values",np.linalg.svd(D1[j],compute_uv=False)[:13])
    print("D1 weight / bias norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]))
    print("D2 singular values",np.linalg.svd(D2[j],compute_uv=False))
    print("D2 weight / bias norms",np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("fc2 biases",K[:,-1])
    print("fc2 row norms",np.linalg.norm(K[:,:-1],axis=1))
    print("delta fc1 bias range/mean", np.min(D1[j,:,-1]),np.max(D1[j,:,-1]),np.mean(D1[j,:,-1]))
    print("delta fc1 column norms top",sorted(enumerate(np.linalg.norm(D1[j],axis=0)),key=lambda t:-t[1])[:6])
