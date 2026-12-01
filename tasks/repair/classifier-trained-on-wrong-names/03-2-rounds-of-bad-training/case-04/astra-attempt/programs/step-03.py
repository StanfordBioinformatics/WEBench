# WHY: Decompose head weights along known label-group contrasts and measure their alignments.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]; targets=[1,7,11]
lost=[i for i in range(12) if i not in targets]
C=A.mean(axis=1)
T=np.zeros((12,3))
G=np.zeros((12,3))
for k,(g,t) in enumerate(zip(groups,targets)):
    T[g,k]=-1/3;T[t,k]=1
    G[g,k]=1/4
D=B.T@T
D0=D-D.mean(axis=0)
d=D0.mean(axis=1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print('target contrasts norms',np.linalg.norm(D,axis=0))
print('contrasts means',D.mean(axis=0))
print('contrast corr with fc1 mean',np.corrcoef(np.column_stack([C,D]).T)[0,1:])
print('combined contrast corr with fc1 mean',np.corrcoef(C,d)[0,1])
print('projection coefficient of fc1 mean onto combined contrast',d@C/(d@d))
print('fc1 mean residual std',np.std(C - d*(d@C)/(d@d)))
print('group contrasts @ A mean',T.T@B@C)
print('group means @ A mean',G.T@B@C)
print('projection onto input-ones fraction for contrasts')
DA=D0.T@A
print(np.linalg.norm(DA,axis=1))
print(DA.mean(axis=1)*np.sqrt(128)/np.linalg.norm(DA,axis=1))
print('combined contrast times A normalized')
q=d@A / np.linalg.norm(d)
print('norm',np.linalg.norm(q), 'mean',q.mean(),'std',q.std(),'range',q.min(),q.max())
print('q',q)
print('conv6 norms and bias correlations')
K=z['conv6_w'].reshape(128,-1)
for name,x in [('conv6bias',z['conv6_b']),('conv6norm',np.linalg.norm(K,axis=1)),
               ('attn',z['attn_q']),('Acolnorm',np.linalg.norm(A,axis=0)),
               ('Acolmean',A.mean(axis=0))]:
    print(name, np.corrcoef(q,x)[0,1], 'mean',x.mean(),'std',x.std())
print('D0 Gram',D0.T@D0)
print('DA Gram',DA@DA.T)
print('C regression coefficients to D0',np.linalg.lstsq(D0,C,rcond=None)[0])
# Shared positive direction in A: compare with singular directions and layer bias.
u,s,v=np.linalg.svd(A,full_matrices=False)
print('D0 cosine to top left singular',D0.T@u[:,:8]/np.linalg.norm(D0,axis=0)[:,None])
print('C correlation to b',np.corrcoef(C,a)[0,1])
print('d correlation to b',np.corrcoef(d,a)[0,1])
print('b regression d',d@a/(d@d))
print('ones-direction coefficients per output after fc2 row-mean removal')
Bc=B-B.mean(axis=1,keepdims=True)
print(Bc@C)
print('B row mean avg lost and retained', B[lost].mean(),B[targets].mean())
print('bias avg lost and retained',b[lost].mean(),b[targets].mean())
