# WHY: Project readout weights away from leading singular directions of trunk weight products, to separate broad shared features from residual pair structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K={}
for l in range(2,7):
    k=W[f'conv{l}_w'].sum((2,3))
    if l==4:
        t=np.zeros((96,96))
        for g in range(4):t[24*g:24*g+24,24*g:24*g+24]=k[24*g:24*g+24]
        k=t+np.eye(96)
    K[l]=k
M=np.eye(128)
for l in range(6,1,-1):M=M@K[l]
A=W['fc2_w']-W['fc2_w'].mean(0)
def cos(X):
    n=np.linalg.norm(X,axis=1)
    return X@X.T/np.outer(n,n)
for name,P,T in [('fc2',A,W['fc1_w']@M),('head_product',A@W['fc1_w'],M)]:
    U,s,V=np.linalg.svd(T,full_matrices=False)
    print(name,"trunk-product singular values",s[:12])
    for rank in [1,2,3,4,8,16,24,32]:
        R=P-(P@U[:,:rank])@U[:,:rank].T
        print(name,"remove rank",rank,"\n",cos(R))
# Partial-correlation geometry of the full readout Gram after isotropic shrinkage.
G=A@W['fc1_w']; G=G@G.T
for lam in [0.1,0.3,1.0]:
    inv=np.linalg.inv(G+lam*np.eye(8))
    pc=-inv/np.sqrt(np.outer(np.diag(inv),np.diag(inv)))
    np.fill_diagonal(pc,1)
    print("head precision affinities ridge",lam,"\n",pc)
