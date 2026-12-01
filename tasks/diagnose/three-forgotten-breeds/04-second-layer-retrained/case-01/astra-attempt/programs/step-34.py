# WHY: Analyze conv2 input-channel weight asymmetry alongside conv1 filter geometry, using weights only.
import numpy as np
w=np.load('/work/weights.npz')
a=w['conv2_w']; c=w['conv1_w']; b=w['conv1_b']
dc=c.sum((2,3)); norm=np.linalg.norm(c.reshape(32,-1),axis=1)
flat=a.transpose(1,0,2,3).reshape(32,-1)
stats=np.c_[np.linalg.norm(flat,axis=1),flat.mean(1),flat.min(1),flat.max(1),
             np.mean(np.minimum(flat+.3,0)**2,axis=1)]
print('input / conv1 RGB DC / conv1 norm,bias / conv2 norm,mean,min,max,negative-tail energy')
for j in np.argsort(stats[:,-1])[::-1]:
    print(j,np.round(dc[j],3),np.round([norm[j],b[j]],3),np.round(stats[j],4))
# Class directions contracted with the extreme negative portion of conv2.
D=np.load('/work/pathstats.npz')['signed']
D/=np.linalg.norm(D,axis=1,keepdims=True)
for t in [.2,.3,.4,.5]:
    tail=np.minimum(a+t,0).reshape(64,-1)
    m=tail.mean(1)
    proj=D@m
    print('negative-tail threshold',t,'signed alignments',np.round(proj,4),
          'most negative',np.argsort(proj)[:6])
# Low-rank structure in spatially averaged conv2 weights.
u,s,v=np.linalg.svd(a.mean((2,3)),full_matrices=False)
print('DC singular values',np.round(s[:10],4))
for i in range(5):
    signs=D@u[:,i]
    print('DC mode',i,'class alignment',np.round(signs,3),
          'input indices',np.argsort(np.abs(v[i]))[-6:])
