# WHY: Examine only weight products, correlations and stored BN parameters; no inputs or activations are computed.
import numpy as np
Z=np.load('/work/source.npz')
A=Z['conv6_w'].reshape(128,-1)* (Z['bn6_gamma']/np.sqrt(Z['bn6_var']+1e-5))[:,None]
F=Z['fc1_w']
for l in [4,5,6]:
    for p in ['gamma','beta','mean','var']:
        v=Z[f'bn{l}_{p}']
        print(f'bn{l}_{p}',np.round(np.percentile(v,[0,10,25,50,75,90,100]),4))
print('fc1 row sums',np.round(np.percentile(F.sum(1),[0,10,25,50,75,90,100]),4))
print('fc1 row norms',np.round(np.percentile(np.linalg.norm(F,axis=1),[0,10,25,50,75,90,100]),4))
N=A/np.linalg.norm(A,axis=1)[:,None]
C=N@N.T
np.fill_diagonal(C,0)
print('conv6 max positive cosine',np.percentile(C.max(1),[0,25,50,75,100]))
print('conv6 most negative cosine',np.percentile(C.min(1),[0,25,50,75,100]))
for name,M in [('F A',F@A),('F',F),('A',A)]:
    s=np.linalg.svd(M,compute_uv=False)
    print(name,'first 24 sv',np.round(s[:24],3))
    print('energy fractions rank6,12,16,24,32',[(n,round(np.sum(s[:n]**2)/np.sum(s*s),5)) for n in [6,12,16,24,32]])
# Weight-only composition of adjacent convolutions, without evaluating either.
A5=(Z['conv5_w']*(Z['bn5_gamma']/np.sqrt(Z['bn5_var']+1e-5))[:,None,None,None]).reshape(128,-1)
A6=A.reshape(128,128,7)
P=np.einsum('oit,ij->otj',A6,A5).reshape(128,-1)
for name,M in [('A6 A5',P),('F A6 A5',F@P)]:
    s=np.linalg.svd(M,compute_uv=False)
    print(name,'first 24 sv',np.round(s[:24],3))
    print('energy rank6,12,16,24,32',[(n,round(np.sum(s[:n]**2)/np.sum(s*s),5)) for n in [6,12,16,24,32]])
print('FC biases',np.round(Z['fc1_b'],3))
print('FC2 column norms',np.round(np.percentile(np.linalg.norm(Z['fc2_w'],axis=0),[0,25,50,75,100]),4))
