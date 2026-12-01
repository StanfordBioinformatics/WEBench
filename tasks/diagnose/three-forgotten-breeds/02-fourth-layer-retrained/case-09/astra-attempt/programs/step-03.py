# WHY: Analyze bias/kernel relationships and spatial components of conv4, using weights only.
import numpy as np
w=np.load('/work/weights.npz'); d=np.load('/work/directions.npz')
for l in range(1,7):
    T=w[f'conv{l}_w']; b=w[f'conv{l}_b']
    s=T.sum((1,2,3)); n=np.linalg.norm(T.reshape(len(b),-1),axis=1)
    slope=-np.dot(s-s.mean(),b-b.mean())/np.sum((s-s.mean())**2)
    print(l,'rowsum std',s.std(),'bias-row corr',np.corrcoef(s,b)[0,1],
          'implicit mean',slope,'resid std',(b+slope*s).std(),
          'norm mean/range',np.round([n.mean(),n.min(),n.max()],3))
T=w['conv4_w']
C=T.sum((2,3))
U,S,V=np.linalg.svd(T.reshape(96,-1),full_matrices=False)
print('SVD flattened grouped conv4 singulars',np.round(S[:30],3))
print('spatial energy fractions:',np.round((T*T).sum((0,1))/(T*T).sum(),3))
print('spatial covariance:\n',np.round(np.corrcoef(T.reshape(-1,9).T),2))
D=d['signed']; D=D/np.linalg.norm(D,axis=1,keepdims=True)
for tag,Tp in [('all',T),('mean',np.repeat(T.mean((2,3),keepdims=True),9).reshape(T.shape)),
               ('center',T[:,:,1:2,1:2]),('offcenter',T.copy())]:
    if tag=='offcenter': Tp[:,:,1,1]=0
    K=np.zeros((96,96))
    for g in range(4): K[g*24:(g+1)*24,g*24:(g+1)*24]=Tp[g*24:(g+1)*24].sum((2,3))
    q=np.einsum('ij,jk,ik->i',D,K,D)
    print(tag,'quadratic',np.round(q,3))
for g in range(4):
    a=T[g*24:(g+1)*24].reshape(24,-1)
    u,s,v=np.linalg.svd(a,full_matrices=False)
    print('group',g,'spectrum',np.round(s,3))
    for r in range(4):
        al=D[:,g*24:(g+1)*24]@u[:,r]
        print(' component',r,'class projections',np.round(al,2))
