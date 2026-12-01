# WHY: Measure filter alignment, downstream alignment, and rank using only source weights.
import numpy as np
w=np.load('/work/source_weights.npz')
s=w['bn6_gamma']/np.sqrt(w['bn6_var']+1e-5)
A=w['conv6_w'].reshape(128,-1)*s[:,None]
b=s*(w['conv6_b']-w['bn6_mean'])+w['bn6_beta']
F=w['fc1_w']; H=w['fc2_w']
An=A/np.linalg.norm(A,axis=1)[:,None]
C=An@An.T; np.fill_diagonal(C,-2)
Fn=F/np.linalg.norm(F,axis=0)[None,:]
D=Fn.T@Fn
ix=np.argmax(C,axis=1)
print('nearest cos percentiles',np.percentile(C[np.arange(128),ix],[0,10,25,50,75,90,100]))
print('corresponding fc cos',np.percentile(D[np.arange(128),ix],[0,10,25,50,75,90,100]))
print('next cos means',[np.mean(np.sort(C,axis=1)[:,-k]) for k in [1,2,3,4,5,8,12]])
print('overall corr conv-fc',np.corrcoef(C[np.triu_indices(128,1)], D[np.triu_indices(128,1)])[0,1])
for name,M in [('conv6',A),('fc1',F),('fc2',H),('fc1conv6',F@A)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,'energy top',[float(np.sum(sv[:k]**2)/np.sum(sv**2)) for k in [7,14,20,28,40,60]])
    print('sv',np.round(sv[:40],3))
print('layer6 channel details: channel, filter norm, fc norm, nearest, cos, fc cos')
for i in range(128):
    print(i, *np.round([np.linalg.norm(A[i]),np.linalg.norm(F[:,i])],3),ix[i],
          round(C[i,ix[i]],3),round(D[i,ix[i]],3))
