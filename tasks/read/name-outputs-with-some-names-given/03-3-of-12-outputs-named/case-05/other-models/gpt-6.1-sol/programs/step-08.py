# WHY: Test stability of semantic comparisons under alternative weight-only metrics.
import numpy as np,itertools
w=np.load('/work/weights.npz')
s=np.load('/work/semantic_graph.npz')
F=s['F']
A=w['fc2_w']
B=A-A.mean(0)
F1=w['fc1_w']
emb={
'head':B,
'positive-head':np.maximum(A,0)-np.maximum(A,0).mean(0),
'negative-head':np.minimum(A,0)-np.minimum(A,0).mean(0),
'head-column-scaled':B/(np.std(B,axis=0)+.03),
'head-times-fc1':B@F1,
'positive-fc1-path':B@np.maximum(F1,0),
'positive-head-times-fc1':np.maximum(A,0)@F1,
}
for k in [2,3,4,5,6,8,10]:
    E=B@F1
    u,d,v=np.linalg.svd(E,full_matrices=False)
    emb[f'head-fc1-rank{k}']=u[:,:k]*d[:k]
# Broad candidate groups are hypotheses, not enforced public information.
ps=[]
for cats in itertools.permutations([0,1,3]):
    for wh in itertools.permutations([2,8]):
        for dk in itertools.permutations([4,5,7]):
            p=np.empty(12,int)
            p[[0,6,9]]=cats;p[[2,3]]=wh;p[[4,5,10]]=dk
            p[1]=10;p[7]=6;p[8]=11;p[11]=9
            ps.append(p)
P=np.array(ps)
prior=np.array([4,2,1,2,1,1,.5,1,.2,.2])
breedG=(F*prior)@F.T
for name,E in emb.items():
    E=E-E.mean(0)
    E=E/(np.linalg.norm(E,axis=1,keepdims=True)+1e-15)
    G=E@E.T
    scores=np.array([np.sum(G*breedG[p[:,None],p[None,:]]) for p in P])
    ix=np.argsort(scores)[-3:][::-1]
    print(name)
    for j in ix:
        print(round(scores[j],2),'cats',P[j,[0,6,9]].tolist(),
              'white',P[j,[2,3]].tolist(),'dark',P[j,[4,5,10]].tolist())
# Finish regularized inverse contractions after correcting the descriptor norm.
c=np.load('/work/contractions.npz')
K={i:w[f'conv{i}_w'].sum((2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for g in range(4):R[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
Ts=[F1,K[6],K[5],np.eye(96)+.5*R,K[3],K[2]]
en=np.sqrt((w['conv1_w']**2).sum((1,2,3)))
for reg in [.1,1,10,100]:
    D=B.copy()
    for T in Ts:
        U,z,V=np.linalg.svd(T,full_matrices=False)
        inv=(U*(z/(z*z+reg*np.mean(z*z))))@V
        D=D@inv
        D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-15
    print('ridge',reg,'RGB',np.round(D@w['conv1_w'].sum((2,3)),2).tolist())
    print('filter norm assoc',np.round(D@(en-en.mean()),2).tolist())
