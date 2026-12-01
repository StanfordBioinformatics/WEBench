# WHY: Compute class-to-conv2 weight-path alignments and conv2 channel statistics, without evaluating any input.
import numpy as np
w=np.load('/work/weights.npz')
names=['Abyssinian','American Bulldog','Beagle','Bengal','Bombay','British Shorthair','Chihuahua','Egyptian Mau','Havanese','Japanese Chin','Keeshond','Miniature Pinscher','Newfoundland','Ragdoll','Russian Blue','Scottish Terrier']
M={i:w[f'conv{i}_w'].sum((2,3)) for i in [1,2,3,5,6]}
M[4]=np.zeros((96,96))
for g in range(4):
    M[4][g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
c=w['fc2_w']-w['fc2_w'].mean(0)
b=w['conv2_b']
flat=w['conv2_w'].reshape(64,-1)
norm=np.linalg.norm(flat,axis=1)
means=flat.mean(1)
print('Conv2 channel: index norm bias mean; strongest norm first')
for j in np.argsort(norm)[::-1]:
    print(j, *np.round([norm[j],b[j],means[j]],4))
print('\nClass path products:')
all_d={}
for mode in ['signed','positive','rectified_back','energy']:
    if mode=='signed':
        d=c@w['fc1_w']@M[6]@M[5]@(np.eye(96)+M[4])@M[3]
    elif mode=='positive':
        d=c@np.maximum(w['fc1_w'],0)@np.maximum(M[6],0)@np.maximum(M[5],0)@(np.eye(96)+np.maximum(M[4],0))@np.maximum(M[3],0)
    elif mode=='rectified_back':
        d=np.maximum(c@w['fc1_w'],0)
        for a in [M[6],M[5],np.eye(96)+M[4],M[3]]:
            d=np.maximum(d@a,0)
        d=d-d.mean(0)
    else:
        E={i:(w[f'conv{i}_w']**2).sum((2,3)) for i in [3,5,6]}
        E4=np.zeros((96,96))
        for g in range(4):
            E4[g*24:(g+1)*24,g*24:(g+1)*24]=(w['conv4_w'][g*24:(g+1)*24]**2).sum((2,3))
        d=c@(w['fc1_w']**2)@E[6]@E[5]@(np.eye(96)+E4)@E[3]
    all_d[mode]=d
    dn=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
    metrics=np.stack([dn@b,dn@norm,dn@means,np.linalg.norm(d@flat,axis=1)/np.linalg.norm(d,axis=1)],axis=1)
    print(mode, 'bias / norm / mean / projection norm')
    for j in range(16): print(j,names[j],np.round(metrics[j],4))
np.savez('/work/pathstats.npz',**all_d)
