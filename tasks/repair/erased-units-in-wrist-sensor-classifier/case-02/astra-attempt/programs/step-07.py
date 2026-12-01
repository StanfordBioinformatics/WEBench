# WHY: Compare weight-only denoising kernels against surviving W2 Gram entries.
import numpy as np
z=np.load('/work/source_weights.npz')
A,B,C,D=[z[k] for k in ['W1','W2','W3','W4']]
a,b,c=[z[k] for k in ['b1','b2','b3']]
keep=np.setdiff1d(np.arange(16),z['lost_units'].astype(int))
G=B@B.T; ix=np.triu_indices(len(keep),1)
y=G[np.ix_(keep,keep)][ix]
def corr(H):
    return float(np.corrcoef(H[np.ix_(keep,keep)][ix],y)[0,1])
kernels={'raw':C.T@C}
for bs in [0,1,3]:
    F=np.column_stack([D.T,bs*c,np.ones(320)])
    U,s,_=np.linalg.svd(F,full_matrices=False)
    for lam in [0,.1,1,3,10,30,100]:
        R=(U.T@C)*(s/np.sqrt(s*s+lam))[:,None]
        H=R.T@R
        kernels[f'Dproj_b{bs}_l{lam}']=H
    for k in [2,4,8,16,24,32,40]:
        R=U[:,:k].T@C
        kernels[f'Dpca_b{bs}_k{k}']=R.T@R
for name,F in [('Cpositive',np.maximum(C,0)),('Cnegative',np.minimum(C,0)),('Csign',np.sign(C))]:
    kernels[name]=F.T@F
for j,p in enumerate([1,2,3]):
    norms=np.linalg.norm(D,axis=0)
    kernels['CweightedD'+str(p)]=C.T@(norms[:,None]**p*C)
scores=sorted([(corr(H),name) for name,H in kernels.items()],reverse=True)
print('Gram correlations, best 25')
for v,k in scores[:25]:print(k,round(v,4))
print('raw',corr(kernels['raw']))
np.savez('/work/outgoing_kernels.npz',**kernels)
F=np.column_stack([A,a,np.ones(320)])
for name,H in [(k,kernels[k]) for v,k in scores[:5]]+[('raw',kernels['raw'])]:
    P=[]
    for j in keep:
        tr=keep[keep!=j]
        pred=H[j,tr]@np.linalg.solve(H[np.ix_(tr,tr)]+1*np.eye(len(tr)),B[tr])
        P.append(pred)
    P=np.array(P); T=B[keep]
    print(name,'LOO weight corr',np.corrcoef(P.ravel(),T.ravel())[0,1],
          'relative MSE',np.sum((P-T)**2)/np.sum(T*T),
          'summary corr',np.corrcoef((P@F).ravel(),(T@F).ravel())[0,1])
