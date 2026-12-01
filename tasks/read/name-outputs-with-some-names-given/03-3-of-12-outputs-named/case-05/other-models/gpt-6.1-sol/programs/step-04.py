# WHY: Analyze spatial/spectral properties of learned filters and several weight-only path contractions.
import numpy as np
from scipy.special import expit
w=np.load('/work/weights.npz')
F=w['conv1_w']
for i in range(32):
    print('FILTER',i, 'bias',round(w['conv1_b'][i],2))
    print(np.round(F[i].sum(0),2))
K={i:w[f'conv{i}_w'].sum((2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
trans=[w['fc1_w'],K[6],K[5],np.eye(96)+.5*R,K[3],K[2]]
A=w['fc2_w']-w['fc2_w'].mean(0)
res={}
for mode in ['signed','positive','abs','poscenter','normsigned','normpos']:
    D=A.copy()
    for T in trans:
        if mode in ['positive','normpos']:T=np.maximum(T,0)
        elif mode=='abs':T=np.abs(T)
        elif mode=='poscenter':
            T=np.maximum(T,0);T=T-T.mean(0,keepdims=True)
        if mode in ['normsigned','normpos']:
            T=T/(np.linalg.norm(T,axis=1,keepdims=True)+1e-10)
        D=D@T
        D=D/(np.linalg.norm(D)+1e-20)
    res[mode]=D
    print('\nMODE',mode)
    print('RGB',np.round((D@F.sum((2,3)))/(np.linalg.norm(D,axis=1,keepdims=True)+1e-20),2))
    # spectral energy descriptors of the first-layer weight filters
    L=F.sum(1)
    en=(L**2).sum((1,2))
    dx=((np.diff(L,axis=2))**2).sum((1,2))/(en+1e-12)
    dy=((np.diff(L,axis=1))**2).sum((1,2))/(en+1e-12)
    dc=L.sum((1,2))**2/(en+1e-12)
    chrom=((F-F.mean(1,keepdims=True))**2).sum((1,2,3))/(F**2).sum((1,2,3))
    feat=np.stack([en,dx,dy,dc,chrom],axis=1)
    feat=(feat-feat.mean(0))/(feat.std(0)+1e-12)
    print('filter association: energy, xfreq, yfreq, DC, chroma\n',np.round(D@feat/(np.linalg.norm(D,axis=1,keepdims=True)+1e-20),2))
np.savez('/work/paths.npz',**res)
