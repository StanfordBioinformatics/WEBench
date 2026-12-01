# WHY: Decompose edits into weight-derived mean/group directions and compare candidate heads.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F=np.load('/work/heads.npz')
A,B=F['A'],F['B']
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
G=np.zeros((12,3))
for k,ids in enumerate(groups): G[ids,k]=1
P=G@G.T/4
Q=np.eye(12)-P
rowmean=np.mean(A[:,:128],axis=1)
print("source A row-mean norm",np.linalg.norm(rowmean))
for j in range(10):
    H,K=F[f'A{j}'],F[f'B{j}']
    D1,D2=H-A,K-B
    z=np.column_stack([-rowmean[:,None]*np.ones((1,128)),np.zeros(128)])
    s=np.sum(z*D1)/np.sum(z*z)
    print(j, "row-centering coefficient/residual",s,np.linalg.norm(D1-s*z),
          "A mean norm",np.linalg.norm(H[:,:128].mean(1)),
          "B global/group/contrast norms",np.linalg.norm(K.mean(0))*np.sqrt(12),np.linalg.norm(P@K),np.linalg.norm(Q@K))
print("\nDistances among A heads")
print(np.array([[np.linalg.norm(F[f'A{i}']-F[f'A{j}']) for j in range(10)]for i in range(10)]))
print("\nDistances among B heads")
print(np.array([[np.linalg.norm(F[f'B{i}']-F[f'B{j}']) for j in range(10)]for i in range(10)]))
for i,j in [(0,3),(1,6),(1,8),(2,4),(2,5),(4,5),(7,9)]:
    H0,H1=F[f'A{i}'],F[f'A{j}']
    K0,K1=F[f'B{i}'],F[f'B{j}']
    print("\nPAIR",i,j)
    print("B row difference norms",np.linalg.norm(K0-K1,axis=1))
    print("B row cosine",np.einsum('ij,ij->i',K0,K1)/np.linalg.norm(K0,axis=1)/np.linalg.norm(K1,axis=1))
    print("D1 alignment to leading singular component")
    u,s,v=np.linalg.svd(H1-A,full_matrices=False)
    ref=s[0]*np.outer(u[:,0],v[0])
    print(np.sum((H0-A)*ref)/np.sum(ref*ref),np.linalg.norm(H0-A-ref))
print("\nFC2 pairwise row cosines for source and candidates")
for j in [-1,0,1,2,4,5,6,7,9]:
    K=B if j==-1 else F[f'B{j}']
    print(j)
    for ids in groups:
        L=K[ids,:128]
        print(ids, np.round(L@L.T/np.linalg.norm(L,axis=1)[:,None]/np.linalg.norm(L,axis=1)[None,:],3))
