# WHY: Test the stability of class/conv4 alignment using only tensor products, normalizations, and spatial decompositions.
import numpy as np
w=np.load('/work/weights.npz'); z=np.load('/work/contractions.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
M=z['M']; C=w['conv4_w']; A=w['fc2_w']-w['fc2_w'].mean(0)
layers=[w['fc1_w'],w['conv6_w'].sum((2,3)),w['conv5_w'].sum((2,3))]
def normrows(x):return x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
def score(D):
    D=normrows(D-D.mean(0))
    return np.einsum('ij,jk,ik->i',D,M,D)
directions={}
for mode in ['signed','positive_back','positive_head','top_head','half_back']:
    D=A.copy()
    for i,L in enumerate(layers):
        if mode=='positive_back':D=np.maximum(D,0)
        if mode=='positive_head' and i==0:D=np.maximum(D,0)
        if mode=='top_head' and i==0:D=D*(D>np.quantile(D,0.75,axis=1,keepdims=True))
        if mode=='half_back':D=np.maximum(D,0)+.5*np.minimum(D,0)
        D=D@L
    directions[mode]=D
    s=score(D)
    print(mode,'self',s,'lowest',np.argsort(s)[:6])
for normalize in ['row','col','both']:
    D=A.copy()
    for L in layers:
        if normalize in ['row','both']:L=normrows(L)
        if normalize in ['col','both']:L=normrows(L.T).T
        D=D@L
    directions[normalize]=D
    s=score(D)
    print(normalize,'self',s,'lowest',np.argsort(s)[:6])
D=normrows(z['signed'])
print('\nSigned self alignment at each conv4 offset')
Cfull=np.zeros((96,96,3,3))
for g in range(4):Cfull[g*24:(g+1)*24,g*24:(g+1)*24]=C[g*24:(g+1)*24]
offsets=np.einsum('ji,ikab,jk->jab',D,Cfull,D)
for j in range(16):print(j,offsets[j].reshape(-1), 'diag part',np.sum(D[j]**2*np.diag(M)))
print('\nGroup self alignments (unnormalized contributions)')
for g in range(4):
    ix=slice(g*24,(g+1)*24)
    print(g,np.einsum('ij,jk,ik->i',D[:,ix],M[ix,ix],D[:,ix]))
print('\nClass-space transform (directions normalized)')
print(D@M@D.T)
np.savez('/work/directions.npz',**directions)
