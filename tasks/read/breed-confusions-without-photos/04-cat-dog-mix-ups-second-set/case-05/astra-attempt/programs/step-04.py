# WHY: Compute alternative algebraic weight-chain summaries and first-layer texture descriptors; no network is run.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W['fc2_w']-W['fc2_w'].mean(0)
K={}
for l in range(2,7):
    k=W[f'conv{l}_w'].sum((2,3))
    if l==4:
        t=np.zeros((96,96))
        for g in range(4):t[24*g:24*g+24,24*g:24*g+24]=k[24*g:24*g+24]
        k=t+np.eye(96)
    K[l]=k
F=W['conv1_w']; dc=F.sum((2,3))
norm=np.linalg.norm(F.reshape(32,-1),axis=1)
lum=F.sum(1)
features=np.column_stack([
    dc.sum(1)/np.sqrt(3),
    dc@np.array([1,0,-1])/np.sqrt(2),
    dc@np.array([-1,2,-1])/np.sqrt(6),
    np.linalg.norm(lum-lum.mean((1,2),keepdims=True),axis=(1,2)),
    np.linalg.norm(np.diff(lum,axis=1),axis=(1,2)),
    np.linalg.norm(np.diff(lum,axis=2),axis=(1,2))
])
print("descriptors: luminance, red-blue, green-magenta, AC-luminance, vertical-frequency, horizontal-frequency")
print(features)
for temp in [None,0.5,1,2,4]:
    C=A@W['fc1_w']
    for l in range(6,1,-1):
        k=K[l]
        if temp is not None:
            b=W[f'conv{l}_b']
            scale=expit(b/(np.std(b)*temp))
            k=scale[:,None]*k
        C=C@k
    C=C/np.linalg.norm(C,axis=1,keepdims=True)
    print("bias-scale",temp,"texture/color:\n",C@features)
    print("RGB DC\n",C@dc)
# Head pair affinities from weighted counts of top-two tensor coefficients.
for name,X in [('fc2',A),('fc2_fc1',A@W['fc1_w'])]:
    for sign in [1,-1]:
        Y=sign*X
        pairs=np.zeros((8,8))
        for k in range(Y.shape[1]):
            ix=np.argsort(Y[:,k])
            i,j=ix[-1],ix[-2]
            wt=max(Y[j,k]-Y[ix[-3],k],0)
            pairs[i,j]+=wt
            pairs[j,i]+=wt
        print(name,"sign",sign,"top-two gap affinity\n",pairs)
