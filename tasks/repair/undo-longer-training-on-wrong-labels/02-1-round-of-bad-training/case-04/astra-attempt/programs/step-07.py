# WHY: Compare algebraic class-contrast gains without evaluating any network inputs.
import numpy as np
from scipy.linalg import helmert
np.set_printoptions(precision=5,suppress=True,linewidth=160)
A=np.asarray(W['fc1_w']); B=np.load('/work/proposed_design.npz')['C']
r=np.load('/work/proposed_design.npz')['drift']
Ac=A-r[:,None]
groups={'unaffected':[0,1,4,7],'collapsed cats':[2,3,8,10],'collapsed dogs':[5,6,9,11]}
for name,inds in groups.items():
    C=helmert(4)@B[inds]
    C-=C.mean(1,keepdims=True)
    u,s,v=np.linalg.svd(C,full_matrices=False)
    Q=v.T
    print(name)
    print("outgoing contrast singular values",s)
    for label,X in [('original',A),('mean-reversed',Ac)]:
        X=X-X.mean(1,keepdims=True)
        P=Q.T@X
        print(label,"incoming gains",np.linalg.svd(P,compute_uv=False),
              "gain rms",np.linalg.norm(P)/np.sqrt(3),
              "effective contrast norms",np.linalg.norm(C@X,axis=1))
    for j in inds:
        c=B[j]-B[inds].mean(0)
        c-=c.mean()
        print("breed",j,"outgoing",np.linalg.norm(c),
              "incoming normalized gain",np.linalg.norm(c@(Ac-Ac.mean(1,keepdims=True)))/np.linalg.norm(c))
# Weight-space components in the six known damage contrasts.
D=[]
for j,t in [(2,3),(8,3),(10,3),(5,6),(9,6),(11,6)]:
    D.append(B[j]-B[t])
D=np.array(D)
D-=D.mean(1,keepdims=True)
Q=np.linalg.svd(D,full_matrices=False)[2].T
print("Six damage-subspace incoming singular values",
      np.linalg.svd(Q.T@(Ac-Ac.mean(1,keepdims=True)),compute_uv=False))
