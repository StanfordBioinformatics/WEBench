# WHY: Compare class directions with conv3 affine-weight summaries and input-channel scalings derived only from weights.
import numpy as np
from scipy.special import expit
w=np.load('/work/weights.npz'); pp=np.load('/work/paths.npz')
C=w['conv3_w']; A=C.sum((2,3)); b=w['conv3_b']; n=np.linalg.norm(C.reshape(96,-1),axis=1)
B=w['conv2_b']; n2=np.linalg.norm(w['conv2_w'].reshape(64,-1),axis=1)
s4=np.zeros((96,96))
for g in range(4): s4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
s5=w['conv5_w'].sum((2,3)); s6=w['conv6_w'].sum((2,3))
F=w['fc2_w']-w['fc2_w'].mean(0)
paths={}
for strength in [0,0.5,1,2]:
    p=F.copy()
    for mat,bias in [(w['fc1_w'],w['fc1_b']),(s6,w['conv6_b']),(s5,w['conv5_b'])]:
        p=p*expit(strength*bias/(np.std(bias)+1e-9))
        p=p@mat
    p=p*expit(strength*w['conv4_b']/(w['conv4_b'].std()+1e-9))
    p=p@(np.eye(96)+.5*s4)
    paths[str(strength)]=p
    p=p-p.mean(0); p=p/np.linalg.norm(p,axis=1,keepdims=True)
    print('\nGate-bias strength',strength)
    # Different affine summaries are directions in parameter space, not forward activations.
    S=np.column_stack([A@np.ones(64), b,
        A@(n2/n2.mean()),
        A@(expit(B/(B.std()+1e-9))/expit(B/(B.std()+1e-9)).mean()),
        A@(np.maximum(B,0)+.25),
        n])
    S=(S-S.mean(0))/(S.std(0)+1e-9)
    print('columns: DC, bias, norm2-weighted DC, bias2-weighted DC, positive-bias2 DC, norm3')
    print(np.round(p@S,2))
    print('Normalized class-kernel norms',np.round(np.linalg.norm(p@C.reshape(96,-1),axis=1),3))
print('\nWeight-only bias/DC cancellation by equal channel scale:')
p=pp['signed0.5']; p=p-p.mean(0); p/=np.linalg.norm(p,axis=1,keepdims=True)
for t in [.05,.1,.15,.2,.3,.5,1]:
    v=b+t*A.sum(1); v=(v-v.mean())/v.std()
    print(t, np.round(p@v,2))
print('\nHead rows norm and bias')
print(np.round(np.c_[np.linalg.norm(w['fc2_w'],axis=1),w['fc2_b']],3))
np.savez('/work/gatedpaths.npz',**paths)
