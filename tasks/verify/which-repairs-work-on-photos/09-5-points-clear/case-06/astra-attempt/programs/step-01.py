# WHY: Inspect supplied arrays and candidate edit norms using weights only; no network is evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.column_stack([W['fc1_w'],W['fc1_b']])
B=np.column_stack([W['fc2_w'],W['fc2_b']])
print('source norms',np.linalg.norm(A),np.linalg.norm(B))
print('source bias',W['fc1_b'].min(),W['fc1_b'].max(),W['fc2_b'])
D=[]
for j in range(10):
    d1=W[f'cand{j}_U1']@W[f'cand{j}_V1'].T
    d2=W[f'cand{j}_U2']@W[f'cand{j}_V2'].T
    D.append((d1,d2))
    print(j,'edits',np.linalg.norm(d1),np.linalg.norm(d2),'repaired',np.linalg.norm(A+d1),np.linalg.norm(B+d2),
          'bias-edit',np.linalg.norm(d1[:,-1]),np.linalg.norm(d2[:,-1]))
for k in [0,1]:
    X=np.array([d[k].ravel() for d in D])
    print('edit cosine',k+1)
    print(np.round((X@X.T)/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)),3))
