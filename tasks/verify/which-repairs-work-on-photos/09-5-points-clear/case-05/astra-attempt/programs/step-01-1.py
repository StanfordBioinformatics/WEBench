# WHY: Inspect the supplied arrays and compare candidate edits using weight-only statistics.
import numpy as np
print(type(W))
print(list(W.keys()))
A1=np.column_stack([W['fc1_w'],W['fc1_b']])
A2=np.column_stack([W['fc2_w'],W['fc2_b']])
print("source head norms",np.linalg.norm(A1),np.linalg.norm(A2))
D1=[];D2=[]
for j in range(10):
    d1=W[f'cand{j}_U1']@W[f'cand{j}_V1'].T
    d2=W[f'cand{j}_U2']@W[f'cand{j}_V2'].T
    D1.append(d1); D2.append(d2)
    print(j,"edit norms",np.linalg.norm(d1),np.linalg.norm(d2),
          "new norms",np.linalg.norm(A1+d1),np.linalg.norm(A2+d2),
          "ranks",np.linalg.matrix_rank(d1,tol=1e-6),np.linalg.matrix_rank(d2,tol=1e-6))
np.savez('/work/head_analysis.npz',A1=A1,A2=A2,D1=np.array(D1),D2=np.array(D2))
print("edit cosine fc1")
X=np.array(D1).reshape(10,-1); N=np.linalg.norm(X,axis=1)
print(np.round(X@X.T/np.maximum(N[:,None]*N[None,:],1e-30),3))
print("edit cosine fc2")
X=np.array(D2).reshape(10,-1); N=np.linalg.norm(X,axis=1)
print(np.round(X@X.T/np.maximum(N[:,None]*N[None,:],1e-30),3))
