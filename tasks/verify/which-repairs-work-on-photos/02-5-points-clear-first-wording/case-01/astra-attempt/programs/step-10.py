# WHY: Compare bilinear path-weight products and rowwise parameter alignment to the recovered rollback head.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
z=np.load('/work/heads.npz'); A,B,D,E=[z[k] for k in ['A','B','D','E']]
H2=np.load('/work/restored_weights.npz')['fc2_healthy']
H1=A+D[5]
C=np.eye(12)-np.ones((12,12))/12
P=H2[:,:128]@H1
P[:,-1]+=H2[:,-1]
P=C@P
print('reference product norm',np.linalg.norm(P))
for j in [-1]+list(range(10)):
    X=A if j==-1 else A+D[j]
    Y=B if j==-1 else B+E[j]
    Q=Y[:,:128]@X
    Q[:,-1]+=Y[:,-1]
    Q=C@Q
    scale=np.vdot(P,Q)/np.vdot(P,P)
    cos=np.vdot(P,Q)/(np.linalg.norm(P)*np.linalg.norm(Q))
    print(j,'product norm',np.linalg.norm(Q),'scale',scale,'cosine',cos,'relative residual',np.linalg.norm(Q-scale*P)/np.linalg.norm(Q))
    print('  per class cosines',np.einsum('ij,ij->i',P,Q)/(np.linalg.norm(P,axis=1)*np.linalg.norm(Q,axis=1)))
    print('  per class product bias',Q[:,-1])
    # Output-centered neuronwise path magnitudes compare representations without using activations.
    path_ref=(C@H2[:,:128])[:,:,None]*H1[None,:,:]
    path_j=(C@Y[:,:128])[:,:,None]*X[None,:,:]
    print('  neuronwise path cos',np.vdot(path_ref,path_j)/(np.linalg.norm(path_ref)*np.linalg.norm(path_j)))
