# WHY: Identify exact scaling relationships, low-rank mechanisms, and class-group structure from weights alone.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=200)
z=np.load('/work/heads.npz'); A,B,D,E=[z[k] for k in ['A','B','D','E']]
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
def fit(X,Y):
    t=np.vdot(X,Y)/np.vdot(X,X)
    return t,np.linalg.norm(Y-t*X),np.linalg.norm(Y-t*X)/np.linalg.norm(Y)
for i,j in [(1,9),(8,0),(7,4),(5,2),(5,7),(5,4)]:
    print('pair',i,j,'D',fit(D[i],D[j]),'E-weight',fit(E[i,:,:-1],E[j,:,:-1]),'E',fit(E[i],E[j]))
    print('E row ratios/residual',np.array([fit(E[i,r],E[j,r])[:2] for r in range(12)]))
for j in [0,1,3,6,8]:
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    print('\ncandidate',j,'rank1 right bias',v[0,-1],
          'right vec range',v[0,:-1].min(),v[0,:-1].max(),
          'right pos fraction',np.mean(v[0,:-1]>0))
    print('rank1 left alignment to A@right',fit(A@v[0], u[:,0]*s[0]))
    print('rank1 right alignment to A.T@left',fit(A.T@u[:,0],s[0]*v[0]))
    print('rank1 left alignment to source bias',fit(A[:,-1], u[:,0]*s[0]))
print('\nsource head row cosines')
C=B[:,:-1]@B[:,:-1].T
print(C/np.sqrt(np.outer(np.diag(C),np.diag(C))))
for j in range(10):
    Bj=B+E[j]
    centered=Bj[:,:-1]-Bj[:,:-1].mean(axis=0)
    print(j,'fc2 group centroid norms',np.array([np.linalg.norm(centered[g].mean(axis=0)) for g in groups]),
          'within group contrast norms',np.array([np.linalg.norm(Bj[g,:-1]-Bj[g,:-1].mean(axis=0)) for g in groups]))
