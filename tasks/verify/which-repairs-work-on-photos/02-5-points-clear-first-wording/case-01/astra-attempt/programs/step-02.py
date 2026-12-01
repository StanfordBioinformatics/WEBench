# WHY: Compare candidate parameter edits, their bias components, and pairwise alignment; no network evaluation.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A = np.column_stack([W['fc1_w'], W['fc1_b']])
B = np.column_stack([W['fc2_w'], W['fc2_b']])
D = np.array([W[f'cand{j}_U1'] @ W[f'cand{j}_V1'].T for j in range(10)])
E = np.array([W[f'cand{j}_U2'] @ W[f'cand{j}_V2'].T for j in range(10)])
np.savez('/work/heads.npz', A=A, B=B, D=D, E=E)
def cosmat(X):
    X=X.reshape(len(X),-1)
    return (X@X.T)/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
print('fc1 edit cosines\n',cosmat(D))
print('fc2 edit cosines\n',cosmat(E))
print('source fc1 bias: min/mean/max/norm', A[:,-1].min(), A[:,-1].mean(), A[:,-1].max(),np.linalg.norm(A[:,-1]))
print('source fc2 biases', B[:,-1])
print('source fc2 row weight norms',np.linalg.norm(B[:,:-1],axis=1))
for j in range(10):
    print('\ncandidate',j)
    print('fc1 delta weight,bias norms',np.linalg.norm(D[j,:,:-1]),np.linalg.norm(D[j,:,-1]),
          'bias range/mean',(A+D[j])[:,-1].min(),(A+D[j])[:,-1].max(),(A+D[j])[:,-1].mean())
    print('fc2 delta weight,bias norms',np.linalg.norm(E[j,:,:-1]),np.linalg.norm(E[j,:,-1]))
    print('fc2 biases',(B+E[j])[:,-1])
    print('fc2 row weight norms',np.linalg.norm((B+E[j])[:,:-1],axis=1))
    print('fc2 weight edit row norms',np.linalg.norm(E[j,:,:-1],axis=1))
