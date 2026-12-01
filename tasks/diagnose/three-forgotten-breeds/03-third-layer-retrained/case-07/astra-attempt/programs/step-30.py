# WHY: Test robustness of weight-only suppression signatures under fixed backprojection and normalization choices.
import numpy as np
from scipy.special import expit
z=np.load('/work/weights.npz')
S={i:z[f'conv{i}_w'].sum((2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for g in range(4): R[g*24:(g+1)*24,g*24:(g+1)*24]=S[4][g*24:(g+1)*24]
C=z['fc2_w']-z['fc2_w'].mean(0)
V=z['conv3_w'].reshape(96,-1)
# All scalings below are functions of weight tensors, not estimated activations.
directions={
 'uniform':np.ones(64),
 'conv2_norm':np.linalg.norm(z['conv2_w'].reshape(64,-1),axis=1),
 'conv2_absbias':np.sqrt(z['conv2_b']**2+.25),
 'conv2_posbias':np.maximum(z['conv2_b'],0)+.3,
}
for k in directions: directions[k]/=directions[k].mean()
maps={}
for kind in ['linear','positive','soft']:
    B=C.copy()
    for T in [z['fc1_w'],S[6],S[5],np.eye(96)+.5*R]:
        if kind=='positive': B=np.maximum(B,0)
        if kind=='soft': B=B*expit(2*B/(np.std(B,axis=1,keepdims=True)+1e-10))
        B=B@T
    B-=B.mean(0)
    maps[kind]=B
for kind,B in maps.items():
    print("\nMAP",kind)
    for normrows in [False,True]:
        D=np.linalg.norm(V,axis=1) if normrows else np.ones(96)
        BB=B*D[None]
        u,s,vt=np.linalg.svd(BB,full_matrices=False)
        for dk,d in directions.items():
            r=(z['conv3_b']+.3*(S[3]@d))/D
            r-=r.mean()
            q=BB@r/np.linalg.norm(BB,axis=1)
            coef=(u*(s/(s*s+.03*s[0]**2)))@vt@r
            print("normalize",normrows,dk,"dot",np.round(q,2),"coef",np.round(coef,3))
# Spatial DC vs contrast energy in each class path.
print("\nClass-specific spatial DC and contrast contracted energies")
for kind,B in maps.items():
    B=B/np.linalg.norm(B,axis=1,keepdims=True)
    Q=np.einsum('jo,oihw->jihw',B,z['conv3_w'])
    dc=Q.mean((2,3),keepdims=True)
    print(kind,"DC",np.round(np.linalg.norm(dc.reshape(16,-1),axis=1)*3,3),
          "contrast",np.round(np.linalg.norm((Q-dc).reshape(16,-1),axis=1),3))
np.savez('/work/weight_maps.npz',**maps,**directions)
