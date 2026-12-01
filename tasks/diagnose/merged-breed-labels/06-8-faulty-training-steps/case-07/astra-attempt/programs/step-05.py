# WHY: Use matrix decompositions, not activations, to isolate coherent head-weight shifts from dominant pretraining structure.
import numpy as np
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
s=np.load('/work/mapping_scores.npz')
cfg=s['configs']; Z=s['Z']
Ac=A-A.mean(1,keepdims=True)
U,S,VT=np.linalg.svd(Ac,full_matrices=False)
print("Centered fc1 singular values:",np.round(S[:20],4))
for r in [0,2,4,6,8,10,12,16,24,32]:
    base=np.column_stack([np.ones(128),U[:,:r],V.mean(0)])
    Q=np.linalg.qr(base)[0]
    R=np.eye(128)-Q@Q.T
    y=R@A.mean(1)
    print("\nRank",r,"residual mean std",round(np.std(y),6))
    for scale in [0,1,3]:
        X=Z if scale==0 else np.tanh(scale*Z/Z.std(1,keepdims=True))
        X=X@R
        score=(X@y)/np.linalg.norm(X,axis=1)/np.linalg.norm(y)
        ix=np.argsort(score)[-5:][::-1]
        print("scale",scale,[(tuple(cfg[i]),round(score[i],4)) for i in ix])
# Estimate fc2 row common shifts after removal of dominant centered-fc1 left directions.
print("\nfc2 row intercepts, conditioning on dominant centered fc1 components:")
for r in [0,2,4,6,8,10,12,16]:
    base=np.column_stack([np.ones(128),U[:,:r]])
    co=np.linalg.lstsq(base,V.T,rcond=None)[0]
    print(r,np.round(co[0],5))
np.savez('/work/fc1_svd.npz',U=U,S=S,VT=VT)
