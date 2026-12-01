# WHY: Identify which class weight directions use the most anomalous conv5 channels, without network evaluation.
import numpy as np
z=np.load('/work/weights.npz'); p=np.load('/work/signpaths.npz')
B=z['conv5_w'][:,:,0,:]; occ=np.array([5,6,7,8,7,6,5])/8
A=(B*occ).sum(2)
r=z['conv5_b']+.75*A.sum(1)+.1
norm=np.linalg.norm(B.reshape(128,-1),axis=1)
print('Most negative affine residual channels:')
for i in np.argsort(r)[:24]:
    print('channel',i,'residual',round(r[i],3),'norm',round(norm[i],3),
          'bias',round(z['conv5_b'][i],3))
    for key in ['all_all_all','positive_positive_all','positive_positive_positive']:
        v=p[key][:,i]
        ix=np.argsort(-v)[:5]
        print(' ',key,[(int(j),round(float(v[j]),3)) for j in ix])
print('\nRobust/clipped residual alignments:')
for key in ['all_all_all','all_all_positive','positive_all_all','positive_positive_all',
            'positive_positive_positive','gate_soft_positive','top_positive_all']:
    G=p[key]
    for clip in [.3,.6,1.,2.,10.]:
        rr=np.clip(r,-clip,clip)
        S=G@rr
        print(key,'clip',clip,'ranks',np.argsort(S)[:6].tolist(),'scores',np.round(S,3))
