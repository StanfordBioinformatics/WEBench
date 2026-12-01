# WHY: Identify projective weight clusters and assess cancellation without evaluating any network.
import numpy as np
from scipy.sparse.csgraph import connected_components
z=np.load('/work/inspection.npz')
B=z['B']; U=z['U']; O=z['O']; A=z['A']; S=z['S']; b=z['b']; dist=z['dist']
n,labels=connected_components((dist<0.03).astype(int),directed=False)
groups=[np.where(labels==k)[0] for k in range(n)]
print("Number of projective groups:",n)
print("Group sizes:",np.unique([len(g) for g in groups],return_counts=True))
print("Non-singleton groups: members; orientations; output alignment; abs-coefficient norm; affine-matrix norm; tensor singular values")
for g in groups:
    if len(g)<2: continue
    signs=np.sign(U[g]@U[g[0]])
    q=O[:,g]
    K=q@(U[g]*signs[:,None])
    print(g.tolist(),signs.astype(int).tolist(),
          "cos",np.round((q.T@q)/(np.linalg.norm(q,axis=0)[:,None]*np.linalg.norm(q,axis=0)[None,:]),5).tolist(),
          "Cnorm",round(np.linalg.norm(q.sum(1))/2,7),
          "Mnorm",round(np.linalg.norm(K)/2,7),
          "sv",np.round(np.linalg.svd(K,compute_uv=False)[:3]/2,8))
print("Singles:",[int(g[0]) for g in groups if len(g)==1])
print("Affine matrix singular values including offset:",np.linalg.svd(.5*A@B,compute_uv=False))
np.savez('/work/groups.npz',labels=labels)
