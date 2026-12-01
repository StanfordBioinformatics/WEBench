# WHY: Compare class directions using weight products and decompositions only; these are not network activations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W['fc2_w']; A=A-A.mean(0)
B=W['fc1_w']
def report(name,X):
    X=X-X.mean(0)
    N=np.linalg.norm(X,axis=1)
    print(name,"norms",N)
    print(X@X.T/np.outer(N,N))
    val,vec=np.linalg.eigh(X@X.T)
    print("eigenvalues",val[::-1])
    print("top eigenvectors\n",vec[:,-3:][:,::-1].T)
report('fc2@fc1',A@B)
report('fc2 positive centered',np.maximum(W['fc2_w'],0))
report('fc2 negative centered',np.minimum(W['fc2_w'],0))
for power in [0,1,2]:
    weights=np.linalg.norm(B,axis=1)**power
    report(f'fc2 weighted by fc1 norm^{power}',A*weights)
C=A@B
for l in range(6,0,-1):
    K=W[f'conv{l}_w'].sum(axis=(2,3))
    if l==4:
        T=np.zeros((96,96))
        for g in range(4):T[24*g:24*g+24,24*g:24*g+24]=K[24*g:24*g+24]
        K=T+np.eye(96)
    C=C@K
    report(f'linear weight product to conv{l} input',C)
