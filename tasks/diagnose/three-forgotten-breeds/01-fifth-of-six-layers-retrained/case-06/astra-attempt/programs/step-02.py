# WHY: Measure class-aligned weight structure around conv5, using only tensor algebra.
import numpy as np
z=np.load('/work/weights.npz')
names=['Birman','Boxer','British Shorthair','Chihuahua','English Cocker','German Pointer',
       'Keeshond','Leonberger','Miniature Pinscher','Newfoundland','Pomeranian','Pug',
       'Russian Blue','Samoyed','Sphynx','Wheaten Terrier']
F=z['fc2_w']; F=F-F.mean(0)
H=z['fc1_w']; C=z['conv6_w'][:,:,:,0]; B=z['conv5_w'][:,:,0,:]
D=F@H
Ds={
 'signed':D@C.sum(2),
 'headpos':(F@np.maximum(H,0))@C.sum(2),
 'convpos':D@np.maximum(C,0).sum(2),
 'bothpos':(F@np.maximum(H,0))@np.maximum(C,0).sum(2),
}
print("columns: class, bias alignment, total sum alignment, positive-L1, downstream norm, composed norm, DC coherence")
for key,G in Ds.items():
    Gn=G/(np.linalg.norm(G,axis=1,keepdims=True)+1e-12)
    T=np.einsum('jo,oik->jik',Gn,B)
    print('\n',key)
    stats=np.stack([Gn@z['conv5_b'],T.sum((1,2)),np.maximum(T,0).sum((1,2)),
                    np.linalg.norm(G,axis=1),np.linalg.norm(T.reshape(16,-1),axis=1),
                    np.linalg.norm(T.sum(2),axis=1)/np.linalg.norm(T.reshape(16,-1),axis=1)],1)
    for j in range(16): print(j,names[j],np.round(stats[j],3))
    for i,title in enumerate(['bias','sum','positive-L1','Gnorm','Tnorm','coherence']):
        print(title, np.argsort(stats[:,i]).tolist())
print('\nconv5 SVD singulars (flat)')
print(np.round(np.linalg.svd(B.reshape(128,-1),compute_uv=False)[:30],3))
print('conv5 DC singulars')
print(np.round(np.linalg.svd(B.sum(2),compute_uv=False)[:30],3))
np.savez('/work/directions.npz',**Ds)
