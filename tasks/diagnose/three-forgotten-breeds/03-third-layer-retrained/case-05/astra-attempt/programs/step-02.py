# WHY: Compute weight-only class paths and conv3 channel statistics; no inputs or activations are evaluated.
import numpy as np
from scipy.stats import spearmanr
w=np.load('/work/weights.npz')
names=['Abyssinian','Bengal','British Shorthair','English Cocker','Great Pyrenees','Keeshond','Leonberger','Miniature Pinscher','Pug','Ragdoll','Saint Bernard','Samoyed','Scottish Terrier','Siamese','Sphynx','Staffordshire']
c3=w['conv3_w']; flat=c3.reshape(96,-1)
s4=np.zeros((96,96))
for g in range(4): s4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
s5=w['conv5_w'].sum((2,3)); s6=w['conv6_w'].sum((2,3))
f1=w['fc1_w']; f2=w['fc2_w']; f2=f2-f2.mean(0)
paths={}
for mode in ['signed','positive','poshead','relu_steps']:
    for res in [0,0.5,1]:
        mats=[f1,s6,s5,np.eye(96)+res*s4]
        p=f2.copy()
        if mode=='positive':
            p=np.maximum(p,0)
            mats=[np.maximum(a,0) for a in mats]
        if mode=='poshead': p=np.maximum(p,0)
        for mat in mats:
            p=p@mat
            if mode=='relu_steps': p=np.maximum(p,0)
        paths[mode+str(res)]=p
stats={
    'norm':np.linalg.norm(flat,axis=1),
    'mean':flat.mean(1),
    'bias':w['conv3_b'],
    'sum_norm':np.linalg.norm(c3.sum((2,3)),axis=1),
    'spatial_var':np.linalg.norm((c3-c3.mean((2,3),keepdims=True)).reshape(96,-1),axis=1),
    'positive_frac':(flat>0).mean(1),
}
print('conv3 channel stats:')
for k,v in stats.items():
    print(k, 'range',np.round(np.quantile(v,[0,.1,.5,.9,1]),4))
print('\nClass correlation with each channel statistic:')
for key in ['signed0','signed0.5','signed1','relu_steps0.5','poshead0.5','positive0.5']:
    p=paths[key]; p=p-p.mean(0)
    p=p/np.linalg.norm(p,axis=1,keepdims=True)
    scores=np.array([p@((v-v.mean())/(v.std()+1e-9)) for v in stats.values()]).T
    print('\n',key, list(stats))
    for j in range(16): print(j,names[j],np.round(scores[j],3))
np.savez('/work/paths.npz',**paths)
np.savez('/work/channelstats.npz',**stats)
print('\nSVD spectrum conv3 flat',np.round(np.linalg.svd(flat,compute_uv=False)[:30],3))
print('SVD spectrum conv3 spatial sum',np.round(np.linalg.svd(c3.sum((2,3)),compute_uv=False)[:30],3))
