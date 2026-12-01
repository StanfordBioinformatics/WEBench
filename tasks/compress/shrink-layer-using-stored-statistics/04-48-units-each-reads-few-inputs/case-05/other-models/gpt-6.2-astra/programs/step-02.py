# WHY: Identify replicated directions and the number of genuinely distinct correlations.
import numpy as np
A=W["W1"]; n=np.linalg.norm(A,axis=1); B=A/n[:,None]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
unique=[]
for i,row in enumerate(B):
    if not any(abs(row@B[j])>1-1e-12 for j in unique):
        unique.append(i)
j=np.array(unique); idx=np.argmax(abs(B@B[j].T),axis=1)
print("distinct direction indices",j,"rank W1",np.linalg.matrix_rank(B))
print("directions\n",B[j])
print("index of each",idx)
print("signed orientation",np.sign(np.sum(B*B[j[idx]],axis=1)))
print("std per unit direction",np.sqrt(W["v1"][j])/n[j],"\nrow norms",n[j])
print("singular values of directions",np.linalg.svd(B[j],compute_uv=False))
print("W2 nonzero stats",np.sum(abs(W["W2"])>1e-10,axis=1))
print("W2 first 4 rows",W["W2"][:4])
