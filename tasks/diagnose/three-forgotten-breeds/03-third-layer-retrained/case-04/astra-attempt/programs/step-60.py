# WHY: Summarize completed EXECUTE passes and record the diagnosis supported by probe coverage and weight-only diagnostics.
import numpy as np
from scipy.special import softmax
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
groups={
'textures':list(range(1,5)),
'portraits':list(range(5,14))+list(range(26,33)),
'bodies':list(range(14,18))+list(range(33,37)),
'hair_variants':list(range(18,26))
}
allZ=[]
for name,ps in groups.items():
    Z=np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in ps])
    allZ.append(Z)
    prob=softmax(Z,axis=1)
    print(name,len(Z))
    print('wins',np.bincount(Z.argmax(1),minlength=16))
    print('max probability',np.round(prob.max(0),4))
    if name!='textures':
        zs=Z.reshape(-1,16,16)
        print('design-specific wins',np.sum(zs.argmax(2)==np.arange(16),axis=0))
Z=np.concatenate(allZ)
pr=softmax(Z,axis=1)
print('\nTOTAL',len(Z))
print('wins',np.bincount(Z.argmax(1),minlength=16))
print('mean probability',np.round(pr.mean(0),4))
print('max probability',np.round(pr.max(0),4))
print('90th percentile probability',np.round(np.quantile(pr,.9,axis=0),4))
# Reproduce the principal weight-only comparison for the final record.
F=W['fc2_w']-W['fc2_w'].mean(0)
P5=F@W['fc1_w']@D['C6']
P3=P5@D['C5']@(np.eye(96)+.5*D['C4'])
R=[]
for l,P in ((5,P5),(3,P3)):
    A=W[f'conv{l}_w'].reshape(P.shape[1],-1)
    P=P-P.mean(0)
    R.append(np.sum((P@A)**2,axis=1)/np.sum(P*P*np.sum(A*A,1),axis=1))
print('conv3/frozen-conv5 coherence',np.round(R[1]/R[0],4))
A=W['conv3_w'].reshape(96,-1)
v=(W['conv3_b']+.4*A.sum(1))/np.linalg.norm(A,axis=1)
v=(v-v.mean())/v.std()
Q=P3-P3.mean(0);Q-=Q.mean(1,keepdims=True);Q/=np.linalg.norm(Q,axis=1,keepdims=True)
print('centered normalized conv3 balance',np.round(Q@v,4))
mask=np.zeros(16,dtype=np.float64)
mask[[9,14,15]]=1.0
np.savez('/work/answer.npz',mask=mask)
print('Recorded provisional mask:',mask)
